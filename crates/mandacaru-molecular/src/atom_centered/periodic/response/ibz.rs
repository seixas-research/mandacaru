//! The response of a crystal solved on its irreducible k-points. A point of the full mesh is
//! `k' = (-1)^tau S_g k` with `k` one of the points the SCF solved and `g` an operation of the
//! group of the grid (`tau`: time reversal), and its bands are taken as the images
//! `Theta^tau g psi_k`. The pair densities, the momentum elements and, above all, the response of
//! the kernel to a transition of `k'` are then the images of those of `k` (a permutation of the
//! grid points with the rotation of the components), so the Poisson and exchange-correlation work
//! is that of the irreducible transitions alone. The matrices are diagonalized in the blocks of
//! the irreducible representations of the whole group of unitary operations, non-Abelian ones
//! included ([`super::irreps`]; the transitions carry a linear representation of the point group:
//! the phases of the little groups cancel between the two bands of a pair): only the rows of one
//! point of each orbit are formed, `A_chi = sum_k W_k^+ (A Q_k)`, and one row of a
//! representation of dimension `d` gives its `d`-fold roots.
use super::{irreps, Matrix, Solid};
use crate::atom_centered::double_group::spinor_lift;
use crate::atom_centered::periodic::solid::blocks::rotation;
use crate::atom_centered::periodic::{
    flip::{cart, fraction},
    symmetry::Operation,
};
use crate::real::MolecularReal;
use mandacaru_math::{linalg::eigen, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// How the components of a field turn under an operation.
#[derive(Clone, Copy)]
pub(super) enum Layout {
    /// Density, then its gradient, then the kinetic density (collinear).
    Collinear { gradient: bool, meta: bool },
    /// Density, the three magnetization components, the gradient of the density and the gradients
    /// of the magnetization (`7 + 3 axis + component`), then (meta-GGA) the kinetic density and
    /// the three spin kinetic densities (16 to 19).
    Spinor { gradient: bool, meta: bool },
}

/// A point of the full mesh: the irreducible point it is the image of, the operation and whether
/// time reversal is applied.
#[derive(Clone, Copy)]
pub(super) struct Point {
    pub source: usize,
    pub op: usize,
    pub reverse: bool,
    fraction: [f64; 3],
}

pub(super) struct Unfold<'a, R: MolecularReal> {
    solid: &'a Solid<R>,
    pub points: Vec<Point>,
    /// The operations (with time reversal) of the group of the state: the average that makes a
    /// field of the irreducible points that of the whole mesh.
    average: Vec<(usize, bool)>,
}

fn integer(d: [f64; 3]) -> bool {
    d.iter().all(|v| (v - v.round()).abs() < 1e-7)
}

impl<'a, R: MolecularReal> Unfold<'a, R> {
    /// The full mesh of a solid built on its space group (`None` when it has none).
    pub fn new(solid: &'a Solid<R>, mesh_points: usize) -> Option<Self> {
        let sym = solid.sym.as_ref()?;
        if solid.operations.len() != sym.len() {
            return None;
        }
        let cell = &solid.grid.cell;
        let reversal_free = !solid.axial;
        let average: Vec<(usize, bool)> = (0..sym.len())
            .flat_map(|g| {
                if reversal_free {
                    vec![(g, false), (g, true)]
                } else {
                    vec![(g, sym.reversal[g])]
                }
            })
            .collect();
        let total = mesh_points.max(1) as f64;
        let mut targets = vec![];
        for (j, k) in solid.full_kpoints.iter().enumerate() {
            targets.push((k.fraction, solid.star[j]));
            if (k.weight * total - 2.).abs() < 1e-6 {
                targets.push((k.fraction.map(|v| -v), solid.star[j]));
            }
        }
        let mut points = vec![];
        for (target, source) in targets {
            let k = cart(cell, solid.kpoints[source].fraction);
            let found = average.iter().find(|&&(g, reverse)| {
                let s = &solid.operations[g].rotation;
                let sign = if reverse { -1. } else { 1. };
                let q: [f64; 3] =
                    std::array::from_fn(|i| sign * (0..3).map(|j| s[i][j] * k[j]).sum::<f64>());
                let f = fraction(cell, q);
                integer(std::array::from_fn(|i| f[i] - target[i]))
            })?;
            points.push(Point {
                source,
                op: found.0,
                reverse: found.1,
                fraction: target,
            });
        }
        Some(Self {
            solid,
            points,
            average,
        })
    }

    /// The operation of the group with this rotation, translation (modulo the lattice) and time
    /// reversal.
    fn find(&self, s: [[f64; 3]; 3], t: [f64; 3], reversal: bool) -> Option<usize> {
        let sym = self.solid.sym.as_ref()?;
        let cell = &self.solid.grid.cell;
        (0..sym.len()).find(|&g| {
            let o = &self.solid.operations[g];
            sym.reversal[g] == reversal
                && (0..3).all(|i| (0..3).all(|j| (o.rotation[i][j] - s[i][j]).abs() < 1e-6))
                && {
                    let d: [f64; 3] = std::array::from_fn(|i| o.translation[i] - t[i]);
                    let f: [f64; 3] = std::array::from_fn(|i| {
                        (0..3).map(|k| d[k] * cell.b[i][k]).sum::<f64>()
                            / (2. * std::f64::consts::PI)
                    });
                    integer(f)
                }
        })
    }

    fn compose(&self, a: usize, b: usize) -> Option<usize> {
        let sym = self.solid.sym.as_ref()?;
        let (x, y): (&Operation, &Operation) =
            (&self.solid.operations[a], &self.solid.operations[b]);
        let s = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| x.rotation[i][k] * y.rotation[k][j]).sum())
        });
        let t = std::array::from_fn(|i| {
            (0..3)
                .map(|k| x.rotation[i][k] * y.translation[k])
                .sum::<f64>()
                + x.translation[i]
        });
        self.find(s, t, sym.reversal[a] != sym.reversal[b])
    }

    fn inverse(&self, a: usize) -> Option<usize> {
        let sym = self.solid.sym.as_ref()?;
        let x = &self.solid.operations[a];
        let s = std::array::from_fn(|i| std::array::from_fn(|j| x.rotation[j][i]));
        let t = std::array::from_fn(|i| {
            -(0..3)
                .map(|k| x.rotation[k][i] * x.translation[k])
                .sum::<f64>()
        });
        self.find(s, t, sym.reversal[a])
    }

    /// The unitary operations (the identity first) and their multiplication table in that list:
    /// `table[a][b]` is `a b`. The identity alone when they do not close.
    fn unitary(&self) -> (Vec<usize>, Vec<Vec<usize>>) {
        let alone = (vec![0], vec![vec![0]]);
        let Some(sym) = self.solid.sym.as_ref() else {
            return alone;
        };
        let group: Vec<usize> = (0..sym.len()).filter(|&g| !sym.reversal[g]).collect();
        let table: Option<Vec<Vec<usize>>> = group
            .iter()
            .map(|&a| {
                group
                    .iter()
                    .map(|&b| {
                        let ab = self.compose(a, b)?;
                        group.iter().position(|&g| g == ab)
                    })
                    .collect()
            })
            .collect();
        match table {
            Some(table) if group.first() == Some(&0) => (group, table),
            _ => alone,
        }
    }

    /// The point `h` takes the point `p` to and the operation `l = g'^-1 h g` of the irreducible
    /// point with whether time reversal is needed to come back to it.
    fn act(&self, h: usize, p: usize) -> Option<(usize, usize, bool)> {
        let cell = &self.solid.grid.cell;
        let from = self.points[p];
        let k = cart(cell, from.fraction);
        let s = &self.solid.operations[h].rotation;
        let q: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| s[i][j] * k[j]).sum());
        let f = fraction(cell, q);
        let to = self.points.iter().position(|x| {
            x.source == from.source && integer(std::array::from_fn(|i| x.fraction[i] - f[i]))
        })?;
        let inner = self.compose(h, from.op)?;
        let l = self.compose(self.inverse(self.points[to].op)?, inner)?;
        Some((to, l, from.reverse != self.points[to].reverse))
    }

    /// The rows `matrix(q, q')` of the components under operation `g`.
    fn matrix(&self, layout: Layout, g: usize) -> Vec<Vec<(usize, f64)>> {
        let s = self.solid.operations[g].rotation;
        let det = rotation(&s).determinant();
        let polar = |base: usize, i: usize| -> Vec<(usize, f64)> {
            (0..3)
                .filter(|&j| s[i][j].abs() > 1e-12)
                .map(|j| (base + j, s[i][j]))
                .collect()
        };
        let mut out = vec![vec![(0, 1.)]];
        match layout {
            Layout::Collinear { gradient, meta } => {
                if gradient {
                    for i in 0..3 {
                        out.push(polar(1, i));
                    }
                }
                if meta {
                    let at = out.len();
                    out.push(vec![(at, 1.)]);
                }
            }
            Layout::Spinor { gradient, meta } => {
                for i in 0..3 {
                    out.push(polar(1, i).into_iter().map(|(q, v)| (q, det * v)).collect());
                }
                if gradient {
                    for i in 0..3 {
                        out.push(polar(4, i));
                    }
                    for axis in 0..3 {
                        for c in 0..3 {
                            let mut row = vec![];
                            for a in 0..3 {
                                for b in 0..3 {
                                    let v = s[axis][a] * det * s[c][b];
                                    if v.abs() > 1e-12 {
                                        row.push((7 + 3 * a + b, v));
                                    }
                                }
                            }
                            out.push(row);
                        }
                    }
                }
                if meta {
                    out.push(vec![(16, 1.)]);
                    for i in 0..3 {
                        out.push(
                            polar(17, i)
                                .into_iter()
                                .map(|(q, v)| (q, det * v))
                                .collect(),
                        );
                    }
                }
            }
        }
        out
    }

    /// The sign time reversal gives component `q`.
    fn parity(layout: Layout, q: usize) -> f64 {
        match layout {
            Layout::Collinear { .. } => 1.,
            Layout::Spinor { .. } => {
                if q == 0 || (4..7).contains(&q) || q == 16 {
                    1.
                } else {
                    -1.
                }
            }
        }
    }

    /// The image under `(g, reverse)` of the fields `source[component][items_source * points]`,
    /// the items `first..first + count` of them, added times `scale` to `out[component]` (items
    /// `count`, from item `at`). `conjugate` is the sign time reversal gives the imaginary part
    /// (`false` for a real field, the imaginary part of a complex one being passed with `true`).
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        layout: Layout,
        (g, reverse): (usize, bool),
        source: &[Vec<R>],
        (stride, first, count): (usize, usize, usize),
        out: &mut [Vec<R>],
        (out_stride, at): (usize, usize),
        imaginary: bool,
        scale: R,
    ) {
        let Some(sym) = self.solid.sym.as_ref() else {
            return;
        };
        let perm = &sym.perm[g];
        for (q, row) in self.matrix(layout, g).iter().enumerate() {
            let mut sign = 1.;
            if reverse {
                sign = Self::parity(layout, q) * if imaginary { -1. } else { 1. };
            }
            for &(from, value) in row {
                let v = R::constant(sign * value) * scale;
                let input = &source[from];
                let output = &mut out[q];
                for (p, &image) in perm.iter().enumerate() {
                    let base = first + p * stride;
                    let target = at + image as usize * out_stride;
                    for e in 0..count {
                        output[target + e] += v * input[base + e];
                    }
                }
            }
        }
    }

    /// The image of the items `first..first + count` of a complex field, written at item `at`.
    #[allow(clippy::too_many_arguments)]
    pub fn image(
        &self,
        layout: Layout,
        point: usize,
        (re, im): (&[Vec<R>], &[Vec<R>]),
        items: (usize, usize, usize),
        (out_re, out_im): (&mut [Vec<R>], &mut [Vec<R>]),
        out_at: (usize, usize),
    ) {
        let p = self.points[point];
        self.add(
            layout,
            (p.op, p.reverse),
            re,
            items,
            out_re,
            out_at,
            false,
            R::ONE,
        );
        self.add(
            layout,
            (p.op, p.reverse),
            im,
            items,
            out_im,
            out_at,
            true,
            R::ONE,
        );
    }

    /// The average of the real fields over the group: the fields summed over the irreducible
    /// points become those of the whole mesh.
    pub fn symmetrize(&self, layout: Layout, fields: &mut [Vec<R>]) {
        let n = fields[0].len();
        let scale = R::constant(1. / self.average.len() as f64);
        let mut out: Vec<Vec<R>> = fields.iter().map(|_| vec![R::ZERO; n]).collect();
        for &op in &self.average {
            self.add(
                layout,
                op,
                fields,
                (1, 0, 1),
                &mut out,
                (1, 0),
                false,
                scale,
            );
        }
        fields.clone_from_slice(&out);
    }

    /// The momentum element of a transition of the irreducible point taken to `point`.
    pub fn momentum(&self, point: usize, p: [Complex<R>; 3]) -> [Complex<R>; 3] {
        let x = self.points[point];
        let s = &self.solid.operations[x.op].rotation;
        std::array::from_fn(|i| {
            let mut v = Complex::new(R::ZERO, R::ZERO);
            for j in 0..3 {
                v += p[j] * Complex::new(R::constant(s[i][j]), R::ZERO);
            }
            if x.reverse {
                -v.conj()
            } else {
                v
            }
        })
    }

    /// The coefficients of the images `l psi` (with time reversal when `reverse`) of the bands
    /// `coefficients` of the irreducible point `k`.
    pub fn carried(
        &self,
        k: usize,
        coefficients: &Matrix<R>,
        l: usize,
        reverse: bool,
    ) -> Option<Matrix<R>> {
        let shells = self.solid.lift_shells.as_ref()?;
        let m = self.solid.m();
        let spin = coefficients.nrows() == 2 * m;
        let u = self.solid.orbital_lift(shells, k, l);
        let lift = if spin {
            spinor_lift(&rotation(&self.solid.operations[l].rotation), &u, false)
        } else {
            u
        };
        let mut w = &lift * coefficients;
        if reverse {
            w = if spin {
                Matrix::<R>::from_fn(2 * m, w.ncols(), |r, c| {
                    if r < m {
                        w[(r + m, c)].conj()
                    } else {
                        -w[(r - m, c)].conj()
                    }
                })
            } else {
                w.map(|z| z.conj())
            };
        }
        Some(w)
    }

    /// The fraction of the point `p` of the mesh.
    pub fn fraction_of(&self, p: usize) -> [f64; 3] {
        self.points[p].fraction
    }

    /// The band representation of `l` (with time reversal when `reverse`) at the irreducible
    /// point of `coefficients`: `l psi_n = sum_m psi_m N[m, n]`.
    fn representation(
        &self,
        k: usize,
        coefficients: &Matrix<R>,
        l: usize,
        reverse: bool,
    ) -> Option<Matrix<R>> {
        let m = self.solid.m();
        let spin = coefficients.nrows() == 2 * m;
        let w = self.carried(k, coefficients, l, reverse)?;
        let s = self.solid.overlap_k(k);
        let sw = if spin {
            let mut sw = Matrix::<R>::zeros(2 * m, w.ncols());
            for half in 0..2 {
                sw.rows_mut(half * m, m)
                    .copy_from(&(s * w.rows(half * m, m)));
            }
            sw
        } else {
            s * w
        };
        Some(coefficients.adjoint() * sw)
    }
}

/// The transitions of one channel: the irreducible elements `(source, i, a)` in the order of the
/// sources, and the band windows of each source.
pub(super) struct Channel<'a, R: MolecularReal> {
    /// `[first, last)` irreducible element of each source.
    pub span: Vec<std::ops::Range<usize>>,
    /// `(occupied, top)` of each source.
    pub window: Vec<(usize, usize)>,
    pub coefficients: &'a [Matrix<R>],
}

/// The full transition space of the channels and the rows the response forms.
pub(super) struct Space<R: MolecularReal> {
    /// Each full element: channel, point, irreducible element.
    pub full: Vec<(usize, usize, usize)>,
    /// The full element of each row.
    pub rows: Vec<usize>,
    /// The rows of each channel.
    pub row_range: Vec<std::ops::Range<usize>>,
    /// The full element of `(channel, point, first irreducible element of the source)`.
    offset: Vec<Vec<usize>>,
    first: Vec<Vec<usize>>,
    /// The symmetry-adapted bases of each block.
    blocks: Vec<Block<R>>,
}

/// One block: the bases `Q_j` (full x n) of the rows `j` of its representation, which share the
/// roots, and `W_k` (rows x n) with `A_block = sum_k W_k^+ (A Q_k)`.
struct Block<R: MolecularReal> {
    q: Vec<Matrix<R>>,
    w: Vec<Matrix<R>>,
}

impl<R: MolecularReal> Space<R> {
    /// The column of the image of irreducible element `e` of `channel` at `point`.
    pub fn column(&self, channel: usize, point: usize, e: usize) -> usize {
        self.offset[channel][point] + (e - self.first[channel][point])
    }

    pub fn new(unfold: &Unfold<R>, channels: &[Channel<R>]) -> Result<Self> {
        let np = unfold.points.len();
        let mut full = vec![];
        let mut offset = vec![vec![0; np]; channels.len()];
        let mut first = offset.clone();
        for (c, channel) in channels.iter().enumerate() {
            for (p, point) in unfold.points.iter().enumerate() {
                let span = channel.span[point.source].clone();
                offset[c][p] = full.len();
                first[c][p] = span.start;
                full.extend(span.map(|e| (c, p, e)));
            }
        }
        let mut space = Self {
            full,
            rows: vec![],
            row_range: vec![],
            offset,
            first,
            blocks: vec![],
        };
        let (group, table) = unfold.unitary();
        if group.len() > 1 && space.adapt(unfold, channels, &group, &irreps::irreps(&table)?)? {
            return Ok(space);
        }
        // The identity alone: every element is a row and one block holds them.
        let nu = space.full.len();
        space.rows = (0..nu).collect();
        space.row_range = (0..channels.len())
            .map(|c| {
                let lo = space.full.iter().position(|f| f.0 == c).unwrap_or(0);
                let hi = space
                    .full
                    .iter()
                    .rposition(|f| f.0 == c)
                    .map_or(lo, |v| v + 1);
                lo..hi
            })
            .collect();
        space.blocks = vec![Block {
            q: vec![Matrix::<R>::identity(nu, nu)],
            w: vec![Matrix::<R>::identity(nu, nu)],
        }];
        Ok(space)
    }

    /// The blocks of the representations `irreps` of the operations `group`; `false` when the
    /// bands kept do not carry a representation (a degenerate level cut by the band window).
    fn adapt(
        &mut self,
        unfold: &Unfold<R>,
        channels: &[Channel<R>],
        group: &[usize],
        irreps: &[irreps::Irrep<R>],
    ) -> Result<bool> {
        let np = unfold.points.len();
        let zero = Complex::new(R::ZERO, R::ZERO);
        let loose = R::constant(1e-6).larger(R::constant(1e3) * R::EPS);
        let nu = self.full.len();
        // The sparse columns of `Q_j` and `W_k` of each representation.
        type Columns<R> = Vec<Vec<Vec<(usize, Complex<R>)>>>;
        let empty = || -> Vec<Columns<R>> {
            irreps
                .iter()
                .map(|irrep| vec![vec![]; irrep.partners.len()])
                .collect()
        };
        let (mut columns, mut duals) = (empty(), empty());
        let mut row_range = vec![];
        for (c, channel) in channels.iter().enumerate() {
            let start = self.rows.len();
            let mut done = vec![false; np];
            for p0 in 0..np {
                if done[p0] {
                    continue;
                }
                let source = unfold.points[p0].source;
                let (o, top) = channel.window[source];
                let nt = o * (top - o);
                let mut images = vec![];
                for &op in group {
                    let Some((to, l, reverse)) = unfold.act(op, p0) else {
                        return Ok(false);
                    };
                    done[to] = true;
                    let Some(mut n) =
                        unfold.representation(source, &channel.coefficients[source], l, reverse)
                    else {
                        return Ok(false);
                    };
                    if unfold.points[to].reverse {
                        n = n.map(|z| z.conj());
                    }
                    for (lo, hi) in [(0, o), (o, top)] {
                        let sub = n.view((lo, lo), (hi - lo, hi - lo)).into_owned();
                        let defect = sub.adjoint() * &sub;
                        let bad = defect.row_iter().enumerate().any(|(i, row)| {
                            row.iter().enumerate().any(|(j, z)| {
                                let one = if i == j { R::ONE } else { R::ZERO };
                                (z.re - one).hyp(z.im) > loose
                            })
                        });
                        if bad {
                            return Ok(false);
                        }
                    }
                    images.push((to, n));
                }
                let mut orbit: Vec<usize> = images.iter().map(|(p, _)| *p).collect();
                orbit.sort_unstable();
                orbit.dedup();
                let row0 = self.rows.len();
                for e in 0..nt {
                    self.rows.push(self.offset[c][p0] + e);
                }
                let dim = orbit.len() * nt;
                // `P(g) E` of every operation: the images of the elements of `p0` over the orbit.
                let moved: Vec<Matrix<R>> = images
                    .iter()
                    .map(|(to, n)| {
                        let mut u = Matrix::<R>::zeros(dim, nt);
                        let at = orbit.iter().position(|p| p == to).unwrap_or(0) * nt;
                        for i in 0..o {
                            for a in o..top {
                                let col = i * (top - o) + (a - o);
                                for j in 0..o {
                                    let left = n[(j, i)].conj();
                                    for bb in o..top {
                                        u[(at + j * (top - o) + (bb - o), col)] +=
                                            left * n[(bb, a)];
                                    }
                                }
                            }
                        }
                        u
                    })
                    .collect();
                let mut found = 0;
                for (chi, irrep) in irreps.iter().enumerate() {
                    let rows = irrep.partners.len();
                    let projected = |j: usize, k: usize| -> Matrix<R> {
                        let mut v = Matrix::<R>::zeros(dim, nt);
                        for (u, &weight) in moved.iter().zip(&irrep.partners[j][k]) {
                            v += u * Complex::new(weight, R::ZERO);
                        }
                        v
                    };
                    let blocks: Vec<Vec<Matrix<R>>> = (0..rows)
                        .map(|j| (0..rows).map(|k| projected(j, k)).collect())
                        .collect();
                    // `[P_j0 E, P_j1 E, ...]`; row 0 spans the image of `P_00`.
                    let joined = |j: usize| -> Matrix<R> {
                        Matrix::<R>::from_fn(dim, rows * nt, |r, c| blocks[j][c / nt][(r, c % nt)])
                    };
                    let v = joined(0);
                    let others: Vec<Matrix<R>> = (1..rows).map(joined).collect();
                    let gram = v.adjoint() * &v;
                    let gram = (&gram + gram.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
                    let (values, vectors) = eigen(gram)?;
                    for (idx, value) in values.iter().enumerate() {
                        if *value <= loose {
                            continue;
                        }
                        found += rows;
                        let norm = Complex::new(R::ONE / value.root(), R::ZERO);
                        let w = vectors.column(idx) * norm;
                        for j in 0..rows {
                            let q = if j == 0 { &v * &w } else { &others[j - 1] * &w };
                            let mut column = vec![];
                            for (slot, &p) in orbit.iter().enumerate() {
                                for e in 0..nt {
                                    let z = q[slot * nt + e];
                                    if z != zero {
                                        column.push((self.offset[c][p] + e, z));
                                    }
                                }
                            }
                            columns[chi][j].push(column);
                        }
                        for k in 0..rows {
                            duals[chi][k]
                                .push((0..nt).map(|e| (row0 + e, w[k * nt + e])).collect());
                        }
                    }
                }
                if found != dim {
                    return Ok(false);
                }
            }
            row_range.push(start..self.rows.len());
        }
        let nr = self.rows.len();
        let dense = |rows: usize, list: &[Vec<(usize, Complex<R>)>]| {
            let mut m = Matrix::<R>::zeros(rows, list.len());
            for (j, column) in list.iter().enumerate() {
                for &(i, z) in column {
                    m[(i, j)] = z;
                }
            }
            m
        };
        self.blocks = columns
            .iter()
            .zip(&duals)
            .filter(|(c, _)| !c[0].is_empty())
            .map(|(c, d)| Block {
                q: c.iter().map(|c| dense(nu, c)).collect(),
                w: d.iter().map(|d| dense(nr, d)).collect(),
            })
            .collect();
        self.row_range = row_range;
        Ok(true)
    }

    /// The full `A` and `B` of the rows `a`, `b` (rows x full): the blocks of the
    /// representations carried back to the transitions.
    pub fn assemble(&self, a: &Matrix<R>, b: &Matrix<R>) -> (Matrix<R>, Matrix<R>) {
        let nu = self.full.len();
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let mut full_a = Matrix::<R>::zeros(nu, nu);
        let mut full_b = full_a.clone();
        for block in &self.blocks {
            let size = block.q[0].ncols();
            let mut a_chi = Matrix::<R>::zeros(size, size);
            let mut b_chi = a_chi.clone();
            for (q, w) in block.q.iter().zip(&block.w) {
                let wh = w.adjoint();
                a_chi += &wh * (a * q);
                b_chi += &wh * (b * q.map(|z| z.conj()));
            }
            let a_chi = (&a_chi + a_chi.adjoint()) * half;
            let b_chi = (&b_chi + b_chi.transpose()) * half;
            for q in &block.q {
                full_a += q * &a_chi * q.adjoint();
                full_b += q * &b_chi * q.transpose();
            }
        }
        (full_a, full_b)
    }

    /// Solves the blocks of the rows `a`, `b` (rows x full) with `solve` and returns every root,
    /// ascending, with the amplitudes on the full space and the hermiticity residual.
    #[allow(clippy::type_complexity)]
    pub fn solve(
        &self,
        a: &Matrix<R>,
        b: &Matrix<R>,
        tda: bool,
        solve: fn(&Matrix<R>, &Matrix<R>, bool) -> Result<(Vec<R>, Matrix<R>, Matrix<R>)>,
    ) -> Result<(Vec<R>, Matrix<R>, Matrix<R>, f64)> {
        let nu = self.full.len();
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let largest = |m: &Matrix<R>| m.iter().fold(R::ZERO, |x, z| x.larger(z.re.hyp(z.im)));
        let (mut size, mut skew) = (R::ZERO, R::ZERO);
        // Each root with its block, row of the representation and place in the block.
        let mut roots: Vec<(R, usize, usize, usize)> = vec![];
        let mut solved = vec![];
        for (index, block) in self.blocks.iter().enumerate() {
            let size_of = block.q[0].ncols();
            let mut a_chi = Matrix::<R>::zeros(size_of, size_of);
            let mut b_chi = a_chi.clone();
            for (q, w) in block.q.iter().zip(&block.w) {
                let wh = w.adjoint();
                a_chi += &wh * (a * q);
                if !tda {
                    b_chi += &wh * (b * q.map(|z| z.conj()));
                }
            }
            size = size.larger(largest(&a_chi));
            skew = skew.larger(largest(&(&a_chi - a_chi.adjoint())));
            let a_chi = (&a_chi + a_chi.adjoint()) * half;
            let b_chi = (&b_chi + b_chi.transpose()) * half;
            let (values, x, y) = solve(&a_chi, &b_chi, tda)?;
            let mut rows = vec![];
            for (j, q) in block.q.iter().enumerate() {
                for (r, v) in values.iter().enumerate() {
                    roots.push((*v, index, j, r));
                }
                rows.push((
                    q * x.columns(0, values.len()),
                    q.map(|z| z.conj()) * y.columns(0, values.len()),
                ));
            }
            solved.push(rows);
        }
        roots.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut x = Matrix::<R>::zeros(nu, roots.len());
        let mut y = x.clone();
        for (n, &(_, block, j, r)) in roots.iter().enumerate() {
            x.set_column(n, &solved[block][j].0.column(r));
            y.set_column(n, &solved[block][j].1.column(r));
        }
        let hermiticity = if size > R::ZERO {
            (skew / size).report()
        } else {
            0.
        };
        Ok((roots.iter().map(|r| r.0).collect(), x, y, hermiticity))
    }

    /// Adds `scale <test_row | response_column>` of the images at every point of the responses
    /// `[test channel][component][point * cols + e]` of the irreducible columns `c0..c1` to the
    /// rows of `target` (rows x full).
    #[allow(clippy::too_many_arguments)]
    pub fn contract(
        &self,
        unfold: &Unfold<R>,
        layout: Layout,
        channels: &[Channel<R>],
        (c0, c1): (usize, usize),
        (resp_re, resp_im): (&[Vec<Vec<R>>], &[Vec<Vec<R>>]),
        tests: &[Vec<(DMatrix<R>, DMatrix<R>)>],
        weight: &[R],
        scale: R,
        target: &mut Matrix<R>,
    ) {
        const WIDTH: usize = 64;
        let n = weight.len();
        let cols = c1 - c0;
        for (ch, test) in tests.iter().enumerate() {
            let rows = self.row_range[ch].clone();
            if rows.is_empty() {
                continue;
            }
            let ncomp = test.len();
            let mut re = vec![vec![R::ZERO; WIDTH * n]; ncomp];
            let mut im = re.clone();
            let mut at: Vec<usize> = Vec::with_capacity(WIDTH);
            let mut flush = |re: &mut Vec<Vec<R>>, im: &mut Vec<Vec<R>>, at: &mut Vec<usize>| {
                if at.is_empty() {
                    return;
                }
                let mut block = Matrix::<R>::zeros(rows.len(), at.len());
                for comp in 0..ncomp {
                    let s_re = DMatrix::from_fn(at.len(), n, |e, g| re[comp][g * WIDTH + e]);
                    let s_im = DMatrix::from_fn(at.len(), n, |e, g| im[comp][g * WIDTH + e]);
                    block +=
                        super::cross_rect((&test[comp].0, &test[comp].1), (&s_re, &s_im), weight);
                }
                for (slot, &column) in at.iter().enumerate() {
                    for (r, row) in rows.clone().enumerate() {
                        target[(row, column)] += block[(r, slot)] * Complex::new(scale, R::ZERO);
                    }
                }
                at.clear();
                for v in re.iter_mut().chain(im.iter_mut()) {
                    v.fill(R::ZERO);
                }
            };
            for (cc, channel) in channels.iter().enumerate() {
                for (p, point) in unfold.points.iter().enumerate() {
                    let span = &channel.span[point.source];
                    let (mut lo, hi) = (span.start.max(c0), span.end.min(c1));
                    while lo < hi {
                        let count = (hi - lo).min(WIDTH - at.len());
                        unfold.image(
                            layout,
                            p,
                            (&resp_re[ch], &resp_im[ch]),
                            (cols, lo - c0, count),
                            (&mut re, &mut im),
                            (WIDTH, at.len()),
                        );
                        at.extend((lo..lo + count).map(|e| self.column(cc, p, e)));
                        lo += count;
                        if at.len() == WIDTH {
                            flush(&mut re, &mut im, &mut at);
                        }
                    }
                }
            }
            flush(&mut re, &mut im, &mut at);
        }
    }

    /// The test planes (rows of a channel x points) of the pair components of the irreducible
    /// elements (`[point * items + e]`).
    #[allow(clippy::type_complexity)]
    pub fn tests(
        &self,
        unfold: &Unfold<R>,
        layout: Layout,
        (re, im): (&[Vec<R>], &[Vec<R>]),
        items: usize,
        n: usize,
    ) -> Vec<Vec<(DMatrix<R>, DMatrix<R>)>> {
        self.row_range
            .iter()
            .map(|rows| {
                let len = rows.len();
                let mut out_re = vec![vec![R::ZERO; len * n]; re.len()];
                let mut out_im = out_re.clone();
                for (slot, row) in rows.clone().enumerate() {
                    let (_, p, e) = self.full[self.rows[row]];
                    unfold.image(
                        layout,
                        p,
                        (re, im),
                        (items, e, 1),
                        (&mut out_re, &mut out_im),
                        (len, slot),
                    );
                }
                out_re
                    .iter()
                    .zip(&out_im)
                    .map(|(r, i)| {
                        (
                            DMatrix::from_column_slice(len, n, r),
                            DMatrix::from_column_slice(len, n, i),
                        )
                    })
                    .collect()
            })
            .collect()
    }
}
