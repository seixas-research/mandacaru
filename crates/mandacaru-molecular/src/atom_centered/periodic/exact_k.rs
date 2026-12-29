//! The exact exchange of a hybrid functional on a k mesh, without folding the mesh into its
//! supercell: a loop over the k-points the orbitals are solved at (the irreducible ones) against
//! every point `k'` of the whole mesh. The pair density of a Bloch function at `k'` and a
//! function at `k`, `conj(psi_k') phi_k`, has the Bloch phase `q = k - k'`, so its potential is
//! the Hartree map of that wave vector ([`super::ewald::Wave`]); the pairs at `q = 0` are periodic
//! and take the Gamma map. The orbitals at `k'` are those of its irreducible point carried by the
//! operation of the space group (of the double group for spinors, `su2(S) x U(k)`, combined with
//! time reversal `T = i sigma_y K` where the operation is antiunitary or the state has no
//! magnetization). At each `k` the points `k'` are reduced further by the little group of `k`
//! (time reversal included): one `k'` per orbit is computed, weighted by the orbit size, and
//! `K(k) = 1/|L| sum_h h(sum_reps |orbit| K_rep)` completes the operator. Without a space group
//! the operations are the identity and time reversal.
//!
//! Only the Gamma kernel has a `G = 0` term; the isolated-hole constant is that of the Born-von
//! Karman supercell of the mesh, so the sum is the one the folded supercell makes, over the pairs
//! of the cell instead of the pairs of the supercell.
use super::{
    bloch::BlochTable,
    ewald::{Electrostatics, Wave, GCUT},
    exchange::{madelung, Terms},
    flip::{cart, fraction},
    lattice::KPoint,
    ri_k::reduced,
    solid::{blocks::rotation, Solid},
    spinor_exchange::{doubled, time_reversal_spin},
};
use crate::atom_centered::double_group::spinor_lift;
use crate::{atom_centered::engine::column_scaled, invalid, real::MolecularReal};
use mandacaru_math::{gemm::real_product, linalg::eigen, product, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::{Arc, Mutex};

type Matrix<R> = DMatrix<Complex<R>>;

/// A transition of the response on the whole mesh: the band `a` over the band `i` of the block
/// `block` carried by the operation `op` (antiunitary when `anti`).
pub(super) struct Term {
    pub block: usize,
    pub op: usize,
    pub anti: bool,
    pub i: usize,
    pub a: usize,
    pub channel: usize,
}

/// The pair densities of one wave vector whose maps, fields and strain derivative are formed at
/// once (the cost of those passes hardly depends on the number of densities).
const PAIRS: usize = 32;

/// The real and imaginary parts of values.
type Planes<R> = (DMatrix<R>, DMatrix<R>);

/// The Hartree-map data per kernel (the range bits) and reduced wave vector (in billionths).
pub(super) type Waves<R> = Mutex<Vec<((u64, [i64; 3]), Arc<Wave<R>>)>>;

/// An element of the group acting on the mesh: a row of the space group, combined with time
/// reversal or not.
#[derive(Clone, Copy)]
pub(super) struct Element {
    op: usize,
    anti: bool,
}

/// What the pair loop needs of the mesh, built once per solid.
pub(super) struct PairMesh<R: MolecularReal> {
    /// Every point of the mesh (both `k` and `-k`), with weights summing to one.
    pub(super) points: Vec<KPoint>,
    /// The Bloch sums of the basis at those points.
    pub(super) table: BlochTable<R>,
    /// For each point, the irreducible point it is the image of and the element that takes it
    /// there.
    pub(super) carrier: Vec<(usize, Element)>,
    /// For each irreducible point, the index of itself in `points`, its little group and the
    /// orbit representatives of the mesh under it with the orbit sizes.
    pub(super) little: Vec<Little>,
    /// The isolated-hole constant of the supercell of the mesh and its strain derivative.
    hole: (f64, [[f64; 3]; 3]),
}

pub(super) struct Little {
    at: usize,
    pub(super) group: Vec<Element>,
    pub(super) reps: Vec<(usize, usize)>,
}

/// The orbitals of one irreducible point (coefficients on the basis, `nc m x bands`) with their
/// occupations.
pub(super) struct Source<R: MolecularReal> {
    pub(super) coefficients: Matrix<R>,
    pub(super) occupations: Vec<R>,
}

fn same(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|i| ((a[i] - b[i]) - (a[i] - b[i]).round()).abs() < 1e-8)
}

impl<R: MolecularReal> Solid<R> {
    /// Whether the exact exchange takes the k mesh of this solid itself (no density fit, and
    /// more than one point: a lone point of the list that is not its own negative stands for
    /// `k` and `-k` of a shifted mesh).
    pub(super) fn exact_on_mesh(&self) -> bool {
        self.fit.is_none()
            && (self.full_kpoints.len() > 1
                || self
                    .full_kpoints
                    .iter()
                    .any(|k| !same(k.fraction, k.fraction.map(|f| -f))))
    }

    /// The image of the k-point `k` (fractional) under an element.
    fn carried_point(&self, k: [f64; 3], e: Element) -> [f64; 3] {
        let cell = &self.grid.cell;
        let kc = cart(cell, k);
        let image: [f64; 3] = match self.operations.get(e.op) {
            Some(op) => std::array::from_fn(|i| (0..3).map(|j| op.rotation[i][j] * kc[j]).sum()),
            None => kc,
        };
        let f = fraction(cell, image);
        if e.anti {
            f.map(|v| -v)
        } else {
            f
        }
    }

    pub(super) fn pair_mesh(&self) -> Result<&PairMesh<R>> {
        if let Some(mesh) = self.pairs.get() {
            return Ok(mesh);
        }
        let built = self.build_pair_mesh()?;
        Ok(self.pairs.get_or_init(|| built))
    }

    fn build_pair_mesh(&self) -> Result<PairMesh<R>> {
        // The list the solid was built on, with the partners a time-reversal merged list left out.
        let mut points = self.full_kpoints.clone();
        if self.time_reversal {
            for i in 0..self.full_kpoints.len() {
                let p = &self.full_kpoints[i];
                let minus = p.fraction.map(|f| -f);
                if !points.iter().any(|q| same(q.fraction, minus)) {
                    points[i].weight = 0.5 * p.weight;
                    points.push(KPoint {
                        fraction: minus,
                        weight: 0.5 * p.weight,
                    });
                }
            }
        }
        // The elements: the operations the orbitals can be lifted by (the identity alone without
        // a group), each antiunitary as the group says, and with time reversal too when the state
        // has it.
        let lifted = self.lift_shells.is_some()
            && self
                .sym
                .as_ref()
                .is_some_and(|s| s.len() == self.operations.len());
        let count = if lifted { self.operations.len() } else { 1 };
        let mut elements = vec![];
        for op in 0..count {
            let flagged = self.sym.as_ref().is_some_and(|s| lifted && s.reversal[op]);
            elements.push(Element { op, anti: flagged });
            if self.time_reversal {
                elements.push(Element { op, anti: !flagged });
            }
        }
        let index = |f: [f64; 3]| (0..points.len()).find(|&j| same(points[j].fraction, f));
        let carrier: Vec<(usize, Element)> = (0..points.len())
            .map(|j| {
                (0..self.kpoints.len())
                    .flat_map(|r| elements.iter().map(move |&e| (r, e)))
                    .find(|&(r, e)| {
                        same(
                            self.carried_point(self.kpoints[r].fraction, e),
                            points[j].fraction,
                        )
                    })
                    .ok_or_else(|| {
                        invalid("a k-point of the mesh is not an image of an irreducible one")
                    })
            })
            .collect::<Result<_>>()?;
        let little = (0..self.kpoints.len())
            .map(|r| {
                let k = self.kpoints[r].fraction;
                let at = index(k).ok_or_else(|| invalid("an irreducible k-point left the mesh"))?;
                let identity = Element { op: 0, anti: false };
                let mut group: Vec<Element> = elements
                    .iter()
                    .copied()
                    .filter(|&e| same(self.carried_point(k, e), k))
                    .collect();
                // A group the mesh is not closed under reduces nothing.
                if group.iter().any(|&e| {
                    points
                        .iter()
                        .any(|p| index(self.carried_point(p.fraction, e)).is_none())
                }) {
                    group = vec![identity];
                }
                let mut seen = vec![false; points.len()];
                let mut reps = vec![];
                for j in 0..points.len() {
                    if seen[j] {
                        continue;
                    }
                    let mut size = 0;
                    for &e in &group {
                        if let Some(i) = index(self.carried_point(points[j].fraction, e)) {
                            size += usize::from(!seen[i]);
                            seen[i] = true;
                        }
                    }
                    reps.push((j, size));
                }
                Ok(Little { at, group, reps })
            })
            .collect::<Result<_>>()?;
        let mesh: [usize; 3] = std::array::from_fn(|axis| {
            let mut values: Vec<i64> = points
                .iter()
                .map(|k| (k.fraction[axis].rem_euclid(1.) * 1e9).round() as i64 % 1_000_000_000)
                .collect();
            values.sort_unstable();
            values.dedup();
            values.len()
        });
        let cell = self.grid.cell.scaled(mesh)?;
        let hole = madelung(&cell, &cell.half_space(GCUT));
        let table = BlochTable::<R>::new(&self.bloch.orbitals, &self.grid, &points);
        Ok(PairMesh {
            points,
            table,
            carrier,
            little,
            hole,
        })
    }

    /// The operator of an element on the Bloch sums of the irreducible point `r` (`nc m x nc m`;
    /// the antiunitary conjugation is applied by the caller).
    fn element_lift(&self, r: usize, e: Element, nc: usize) -> Matrix<R> {
        let m = self.m();
        let spatial = match &self.lift_shells {
            Some(shells) if self.operations.len() > e.op && e.op > 0 => {
                self.orbital_lift(shells, r, e.op)
            }
            _ => Matrix::<R>::identity(m, m),
        };
        if nc == 1 {
            spatial
        } else if e.op > 0 {
            spinor_lift(&rotation(&self.operations[e.op].rotation), &spatial, false)
        } else {
            doubled(&spatial)
        }
    }

    /// The coefficients `c` of the orbitals at `r` carried by an element.
    pub(super) fn carried_orbitals(
        &self,
        r: usize,
        e: Element,
        c: &Matrix<R>,
        nc: usize,
    ) -> Matrix<R> {
        let out = self.element_lift(r, e, nc) * c;
        if !e.anti {
            return out;
        }
        let out = out.map(|z| z.conj());
        if nc == 1 {
            out
        } else {
            time_reversal_spin::<R>(self.m()) * out
        }
    }

    /// The operator `f` at `r` carried by an element of its little group.
    pub(super) fn carried_operator(
        &self,
        r: usize,
        e: Element,
        f: &Matrix<R>,
        nc: usize,
    ) -> Matrix<R> {
        let u = self.element_lift(r, e, nc);
        let out = &u * f * u.adjoint();
        if !e.anti {
            return out;
        }
        let out = out.map(|z| z.conj());
        if nc == 1 {
            out
        } else {
            let j = time_reversal_spin::<R>(self.m());
            &j * out * j.adjoint()
        }
    }

    /// The occupied orbitals of the irreducible point `r` whose density matrix is invariant under
    /// its little group: the state's own bands when it is (to roundoff), else the natural
    /// orbitals of the average over the group (a partly filled degenerate level).
    pub(super) fn invariant_source(
        &self,
        mesh: &PairMesh<R>,
        r: usize,
        coefficients: &Matrix<R>,
        occupations: &[R],
        nc: usize,
    ) -> Result<Source<R>> {
        let used = self.used_bands(occupations);
        let own = Source {
            coefficients: coefficients.select_columns(&used),
            occupations: used.iter().map(|&i| occupations[i]).collect(),
        };
        let group = &mesh.little[r].group;
        if group.len() < 2 || used.is_empty() {
            return Ok(own);
        }
        let dim = coefficients.nrows();
        let mut p = Matrix::<R>::zeros(dim, dim);
        for (i, f) in own.occupations.iter().enumerate() {
            let c = own.coefficients.column(i);
            p += c * c.adjoint() * Complex::new(*f, R::ZERO);
        }
        let mut mean = Matrix::<R>::zeros(dim, dim);
        for &e in group {
            mean += self.carried_operator(r, e, &p, nc);
        }
        mean *= Complex::new(R::constant(1. / group.len() as f64), R::ZERO);
        let biggest = |a: &Matrix<R>| {
            a.iter()
                .map(|z| z.re.hyp(z.im))
                .fold(R::ZERO, |x, y| if y > x { y } else { x })
        };
        // Set per type: 1e-9 of the density matrix, or a thousand roundoffs of the scalar.
        let limit = R::constant(1e-9).larger(R::constant(1e3) * R::EPS) * biggest(&p);
        if biggest(&(&mean - &p)) <= limit {
            return Ok(own);
        }
        let one = self.one_body(r).0;
        let s = if nc == 1 { one.clone() } else { doubled(one) };
        let (values, vectors) = eigen(s)?;
        let half = Matrix::<R>::from_fn(dim, dim, |i, j| {
            vectors[(i, j)] * Complex::new(values[j].root(), R::ZERO)
        }) * vectors.adjoint();
        let back = Matrix::<R>::from_fn(dim, dim, |i, j| {
            vectors[(i, j)] * Complex::new(R::ONE / values[j].root(), R::ZERO)
        }) * vectors.adjoint();
        let m = &half * mean * &half;
        let m = (&m + m.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
        let (natural, w) = eigen(m)?;
        // Signed weights (`signed_weights`): the largest magnitude sets the floor of both signs.
        let signed = self.reads_signed_weights();
        let top = if signed {
            natural[dim - 1].larger(natural[0].mag())
        } else {
            natural[dim - 1]
        };
        let floor = R::constant(100.) * R::EPS * top;
        let keep: Vec<usize> = (0..dim)
            .filter(|&i| natural[i] > floor || (signed && natural[i] < -floor))
            .collect();
        Ok(Source {
            coefficients: back * w.select_columns(&keep),
            occupations: keep.iter().map(|&i| natural[i]).collect(),
        })
    }

    /// The values (one `points x bands` pair per spin component) of the coefficients `c` on the
    /// Bloch sums of the point `j` of the mesh.
    fn values_at(&self, mesh: &PairMesh<R>, j: usize, c: &Matrix<R>, nc: usize) -> Vec<Planes<R>> {
        let m = self.m();
        let bloch = mesh.table.full(&self.ctx, &self.grid, j);
        (0..nc)
            .map(|s| {
                let part = DMatrix::from_fn(m, c.ncols(), |a, i| c[(s * m + a, i)]);
                bloch.value.bands(&part)
            })
            .collect()
    }

    /// The map data of the wave vector `fraction` (reduced to the first zone), built once per
    /// kernel.
    fn exchange_wave(&self, omega: f64, fraction: [f64; 3]) -> Arc<Wave<R>> {
        let key = (omega.to_bits(), fraction.map(|f| (f * 1e9).round() as i64));
        {
            let held = self.waves.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, wave)) = held.iter().find(|(k, _)| *k == key) {
                return wave.clone();
            }
        }
        // `q = -q` (every `q` of a mesh direction of two points): a real map at half the cost.
        let wave = Arc::new(self.exchange_es(omega).wave_paired(&self.grid, fraction));
        let mut held = self.waves.lock().unwrap_or_else(|e| e.into_inner());
        held.push((key, wave.clone()));
        wave
    }

    /// Evaluates the exchange contributions of a batch of `(k, j, band, weight)` pairs that all
    /// share the same reduced wave vector `wave` (`None` at Gamma), amortizing the Ewald real-space
    /// harmonic/interpolation and reciprocal-phase setup across all pairs in the group. `bra` is
    /// the basis at the irreducible point (`m x points`), `ket[j]` the orbitals at the mesh point
    /// `j` per spin component.
    #[allow(clippy::too_many_arguments)]
    fn exact_exchange_group(
        &self,
        (es, wave): (&Electrostatics<R>, Option<&Wave<R>>),
        bra: &[Planes<R>],
        ket: &[Vec<Planes<R>>],
        items: &[(usize, usize, usize, R)],
        ops: &mut [Matrix<R>],
    ) -> Result<()> {
        let m = self.m();
        let n = self.grid.len();
        let nc = ops.first().map_or(1, |o| o.nrows() / m);
        let dim = nc * m;
        let cap = (64 / dim.max(1)).max(1);
        for chunk in items.chunks(cap) {
            let rows = chunk.len() * dim;
            let mut re = DMatrix::<R>::zeros(rows, n);
            let mut im = DMatrix::<R>::zeros(rows, n);
            for (idx, &(k, j, band, _)) in chunk.iter().enumerate() {
                let (bra_re, bra_im) = &bra[k];
                for (s, (ket_re, ket_im)) in ket[j].iter().enumerate() {
                    let row0 = idx * dim + s * m;
                    for g in 0..n {
                        let (xr, xi) = (ket_re[(g, band)], ket_im[(g, band)]);
                        for a in 0..m {
                            re[(row0 + a, g)] = xr * bra_re[(a, g)] + xi * bra_im[(a, g)];
                            im[(row0 + a, g)] = xr * bra_im[(a, g)] - xi * bra_re[(a, g)];
                        }
                    }
                }
            }
            es.exchange_points
                .fetch_add(re.len(), std::sync::atomic::Ordering::Relaxed);
            let (vre, vim) = match wave {
                Some(wave) => es.mean_wave(&self.grid, wave, (&re, &im))?,
                None => {
                    let small = R::constant(1e-9);
                    let vre = es.mean_potential_many(&self.grid, &re)?;
                    let vim = if im.iter().any(|v| v.mag() > small) {
                        es.mean_potential_many(&self.grid, &im)?
                    } else {
                        DMatrix::zeros(rows, n)
                    };
                    (vre, vim)
                }
            };
            for (idx, &(k, _, _, weight)) in chunk.iter().enumerate() {
                let row0 = idx * dim;
                let re_i = re.rows(row0, dim).into_owned();
                let im_i = im.rows(row0, dim).into_owned();
                let vre_i = vre.rows(row0, dim).into_owned();
                let vim_i = vim.rows(row0, dim).into_owned();
                // `sum_g w_g conj(rho_a) V_b`.
                let (wre, wim) = (
                    column_scaled(&re_i, &self.weight),
                    column_scaled(&im_i, &self.weight),
                );
                let (vre_t, vim_t) = (vre_i.transpose(), vim_i.transpose());
                let gre = real_product(&wre, &vre_t) + real_product(&wim, &vim_t);
                let gim = real_product(&wre, &vim_t) - real_product(&wim, &vre_t);
                let op = &mut ops[k];
                for a in 0..dim {
                    for b in 0..dim {
                        op[(a, b)] += Complex::new(-weight * gre[(a, b)], -weight * gim[(a, b)]);
                    }
                }
            }
        }
        Ok(())
    }

    /// The orbit representatives of every irreducible point grouped by the wave vector `k - k'`
    /// (`None` at Gamma): `(irreducible point, mesh point, orbit size)`.
    #[allow(clippy::type_complexity)]
    fn pair_waves(
        &self,
        mesh: &PairMesh<R>,
    ) -> Vec<(Option<[f64; 3]>, Vec<(usize, usize, usize)>)> {
        let mut groups: Vec<(Option<[f64; 3]>, Vec<(usize, usize, usize)>)> = vec![];
        for (r, little) in mesh.little.iter().enumerate() {
            for &(j, size) in &little.reps {
                let q: [f64; 3] = std::array::from_fn(|i| {
                    self.kpoints[r].fraction[i] - mesh.points[j].fraction[i]
                });
                let (qr, at_gamma) = reduced(q);
                let key = (!at_gamma).then_some(qr);
                let found = groups.iter_mut().find(|(g, _)| match (g, key) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same(*a, b),
                    _ => false,
                });
                match found {
                    Some((_, pairs)) => pairs.push((r, j, size)),
                    None => groups.push((key, vec![(r, j, size)])),
                }
            }
        }
        groups
    }

    /// The orbitals at every mesh point the pair loop needs, with their occupations, for one spin
    /// channel.
    #[allow(clippy::type_complexity)]
    fn pair_kets(
        &self,
        mesh: &PairMesh<R>,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        nc: usize,
    ) -> Result<(Vec<Vec<Planes<R>>>, Vec<Vec<R>>)> {
        let sources: Vec<Source<R>> = (0..self.kpoints.len())
            .map(|r| self.invariant_source(mesh, r, &coefficients[r], &occupations[r], nc))
            .collect::<Result<_>>()?;
        let mut needed = vec![false; mesh.points.len()];
        for little in &mesh.little {
            for &(j, _) in &little.reps {
                needed[j] = true;
            }
        }
        let mut values = Vec::with_capacity(needed.len());
        let mut filled = Vec::with_capacity(needed.len());
        for (j, &need) in needed.iter().enumerate() {
            self.ctx.check_cancelled()?;
            let (r, e) = mesh.carrier[j];
            let source = &sources[r];
            if need && !source.occupations.is_empty() {
                let c = self.carried_orbitals(r, e, &source.coefficients, nc);
                values.push(self.values_at(mesh, j, &c, nc));
                filled.push(source.occupations.clone());
            } else {
                values.push(vec![]);
                filled.push(vec![]);
            }
        }
        Ok((values, filled))
    }

    /// The opposite-spin and same-spin second-order correlation per cell of a closed-shell
    /// state on the whole k mesh ([`Solid::second_order`] summed over momentum-conserving pairs):
    /// `os = sum |g|^2 / D / N^3`, `ss = sum Re conj(g) (g - g_x) / D / N^3` with
    /// `g = (i k_i a k_a | j k_j b k_b)`, `g_x = (i k_i b k_b | j k_j a k_a)`,
    /// `k_b = k_i + k_j - k_a` and `D = e_i + e_j - e_a - e_b`. The orbitals of the other points
    /// are the images of the irreducible ones; the occupied levels lose the isolated-hole
    /// constant `fraction v_M` of the mesh.
    pub(super) fn second_order_mesh(
        &self,
        coefficients: &[Matrix<R>],
        eigenvalues: &[Vec<R>],
        occupied: &[usize],
        fraction: f64,
    ) -> Result<(R, R)> {
        let mesh = self.pair_mesh()?;
        let (m, n, count) = (self.m(), self.grid.len(), mesh.points.len());
        // The occupied bands of every mesh point (a metal fills its points unequally), and the
        // ranges that hold the occupied and the virtual bands of them all.
        let own: Vec<usize> = mesh.carrier.iter().map(|&(r, _)| occupied[r]).collect();
        let o = own.iter().copied().max().unwrap_or(0);
        let lowest = own.iter().copied().min().unwrap_or(0);
        let v = m - lowest;
        let shift = R::constant(fraction * mesh.hole.0);
        let levels: Vec<Vec<R>> = mesh
            .carrier
            .iter()
            .map(|&(r, _)| {
                eigenvalues[r]
                    .iter()
                    .enumerate()
                    .map(|(p, e)| if p < occupied[r] { *e - shift } else { *e })
                    .collect()
            })
            .collect();
        // The orbitals at the points, one Coulomb table per momentum transfer and the pair
        // densities of two transfers with their potentials, held to the end.
        let rows = count * o * v;
        let words = product(&[2, count, m, n])?
            .checked_add(product(&[2, count, rows, rows])?)
            .and_then(|w| w.checked_add(product(&[12, rows, n]).ok()?))
            .ok_or_else(|| invalid("the second-order tables of the mesh overflow"))?;
        let _held = self
            .ctx
            .reserve(product(&[words, std::mem::size_of::<R>()])?)?;
        let values: Vec<Planes<R>> = mesh
            .carrier
            .iter()
            .enumerate()
            .map(|(j, &(r, e))| {
                let c = self.carried_orbitals(r, e, &coefficients[r], 1);
                self.values_at(mesh, j, &c, 1).swap_remove(0)
            })
            .collect();
        let point = |f: [f64; 3]| {
            (0..count)
                .find(|&j| same(mesh.points[j].fraction, f))
                .ok_or_else(|| invalid("the k mesh is not closed under its differences"))
        };
        // The momentum transfers `q = k_a - k_i` of the mesh, `k_a` for every `q` and `k_i`,
        // the transfer of every pair of points and the opposite of every transfer.
        let origin = mesh.points[0].fraction;
        let transfers: Vec<[f64; 3]> = mesh
            .points
            .iter()
            .map(|p| std::array::from_fn(|i| p.fraction[i] - origin[i]))
            .collect();
        let shifted = |k: usize, q: [f64; 3]| {
            point(std::array::from_fn(|i| mesh.points[k].fraction[i] + q[i]))
        };
        let above: Vec<Vec<usize>> = transfers
            .iter()
            .map(|&q| (0..count).map(|k| shifted(k, q)).collect::<Result<_>>())
            .collect::<Result<_>>()?;
        let transfer = |ki: usize, ka: usize| above.iter().position(|a| a[ki] == ka).unwrap_or(0);
        let opposite: Vec<usize> = (0..count).map(|q| transfer(above[q][0], 0)).collect();
        // `rho_ia = conj(psi_i k) psi_a k+q` for every `k`, `i` and `a` (`rows x points`).
        let densities = |q: usize| -> Planes<R> {
            let mut re = DMatrix::<R>::zeros(rows, n);
            let mut im = DMatrix::<R>::zeros(rows, n);
            for k in 0..count {
                let (bra_re, bra_im) = &values[k];
                let (ket_re, ket_im) = &values[above[q][k]];
                let above_own = own[above[q][k]];
                for g in 0..n {
                    for i in 0..own[k] {
                        let (xr, xi) = (bra_re[(g, i)], bra_im[(g, i)]);
                        for a in above_own - lowest..v {
                            let (yr, yi) = (ket_re[(g, lowest + a)], ket_im[(g, lowest + a)]);
                            let row = (k * o + i) * v + a;
                            re[(row, g)] = xr * yr + xi * yi;
                            im[(row, g)] = xr * yi - xi * yr;
                        }
                    }
                }
            }
            (re, im)
        };
        // `(i k_i a k_i+q | j k_j b k_j-q)` of every transfer.
        let mut tables: Vec<Planes<R>> = Vec::with_capacity(count);
        for q in 0..count {
            self.ctx.check_cancelled()?;
            let (re, im) = densities(q);
            let (sre, sim) = densities(opposite[q]);
            let (minus, at_gamma) = reduced(transfers[opposite[q]]);
            let (vre, vim) = if at_gamma {
                (
                    self.es.mean_potential_many(&self.grid, &sre)?,
                    self.es.mean_potential_many(&self.grid, &sim)?,
                )
            } else {
                let wave = self.exchange_wave(0., minus);
                self.es.mean_wave(&self.grid, &wave, (&sre, &sim))?
            };
            let (wre, wim) = (
                column_scaled(&re, &self.weight),
                column_scaled(&im, &self.weight),
            );
            let (vre, vim) = (vre.transpose(), vim.transpose());
            tables.push((
                real_product(&wre, &vre) - real_product(&wim, &vim),
                real_product(&wre, &vim) + real_product(&wim, &vre),
            ));
        }
        let (mut os, mut ss) = (R::ZERO, R::ZERO);
        for ki in 0..count {
            for kj in 0..count {
                for q in 0..count {
                    let (ka, kb) = (above[q][ki], above[opposite[q]][kj]);
                    let other = transfer(ki, kb);
                    for i in 0..own[ki] {
                        for j in 0..own[kj] {
                            for a in own[ka] - lowest..v {
                                for b in own[kb] - lowest..v {
                                    let denominator = levels[ki][i] + levels[kj][j]
                                        - levels[ka][lowest + a]
                                        - levels[kb][lowest + b];
                                    if denominator.mag() < R::constant(1e-6) {
                                        return Err(invalid(
                                            "a second-order denominator is below 1e-6 Ha: the occupied and virtual levels touch",
                                        ));
                                    }
                                    let direct = ((ki * o + i) * v + a, (kj * o + j) * v + b);
                                    let swapped = ((ki * o + i) * v + b, (kj * o + j) * v + a);
                                    let (gr, gi) = (tables[q].0[direct], tables[q].1[direct]);
                                    let (xr, xi) =
                                        (tables[other].0[swapped], tables[other].1[swapped]);
                                    os += (gr * gr + gi * gi) / denominator;
                                    ss += (gr * (gr - xr) + gi * (gi - xi)) / denominator;
                                }
                            }
                        }
                    }
                }
            }
        }
        let norm = R::constant(1. / (count * count * count) as f64);
        Ok((os * norm, ss * norm))
    }

    /// The exact-exchange terms of `A` and `B` of a hybrid between transitions at the points of
    /// the whole mesh: `A[ia k, jb k'] -= c (ab | ji) / N`, `B[ia k, jb k'] -= c (aj | bi) / N`
    /// with `a`, `i` at `k` and `b`, `j` at `k'`, and the isolated-hole term `c v_M` on the
    /// diagonal of `A`. `terms` are the transitions of the columns, `rows` those of the rows; the
    /// orbitals of a term are those of its block carried by its operation, the images the response
    /// takes its pair densities from.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exchange_response_mesh(
        &self,
        coefficients: &[Matrix<R>],
        terms: &[Term],
        rows: &[usize],
        (fraction, omega): (f64, f64),
        points: usize,
        tda: bool,
        (a_matrix, b_matrix): (&mut Matrix<R>, &mut Matrix<R>),
    ) -> Result<()> {
        let mesh = self.pair_mesh()?;
        let (m, n, nk) = (self.m(), self.grid.len(), self.kpoints.len());
        let nc = coefficients[0].nrows() / m;
        let es = self.exchange_es(omega);
        let vm = if omega > 0. { 0. } else { mesh.hole.0 };
        // The orbitals of every (block, operation) the terms use, at their mesh points.
        let mut keys: Vec<(usize, usize, bool)> = vec![];
        let mut sets: Vec<(usize, Vec<Planes<R>>)> = vec![];
        let mut set_of = Vec::with_capacity(terms.len());
        // Those orbitals and the pair densities and potentials of one pair of sets (at most one
        // density per pair of bands), held to the end.
        let mut distinct: Vec<(usize, usize, bool)> =
            terms.iter().map(|t| (t.block, t.op, t.anti)).collect();
        distinct.sort_unstable();
        distinct.dedup();
        let bands = coefficients[0].ncols();
        let pairs = product(&[bands, bands])?.min(product(&[rows.len(), terms.len()])?);
        let words = product(&[2, distinct.len(), nc, bands, n])?
            .checked_add(product(&[4, pairs, n])?)
            .ok_or_else(|| invalid("the orbitals of the mesh response overflow"))?;
        let _held = self
            .ctx
            .reserve(product(&[words, std::mem::size_of::<R>()])?)?;
        for term in terms {
            let key = (term.block, term.op, term.anti);
            let found = keys.iter().position(|k| *k == key);
            let s = match found {
                Some(s) => s,
                None => {
                    self.ctx.check_cancelled()?;
                    let r = term.block % nk;
                    let e = Element {
                        op: term.op,
                        anti: term.anti,
                    };
                    let target = self.carried_point(self.kpoints[r].fraction, e);
                    let j = (0..mesh.points.len())
                        .find(|&j| same(mesh.points[j].fraction, target))
                        .ok_or_else(|| invalid("a transition of the response left the k mesh"))?;
                    let c = self.carried_orbitals(r, e, &coefficients[term.block], nc);
                    sets.push((j, self.values_at(mesh, j, &c, nc)));
                    keys.push(key);
                    keys.len() - 1
                }
            };
            set_of.push(s);
        }
        // `conj(psi_x) psi_y` of the sets `u` and `v` at the point `g`.
        let pair = |u: usize, x: usize, v: usize, y: usize, g: usize| {
            let (mut re, mut im) = (R::ZERO, R::ZERO);
            for (p, q) in sets[u].1.iter().zip(&sets[v].1) {
                let (xr, xi) = (p.0[(g, x)], p.1[(g, x)]);
                let (yr, yi) = (q.0[(g, y)], q.1[(g, y)]);
                re += xr * yr + xi * yi;
                im += xr * yi - xi * yr;
            }
            (re, im)
        };
        let scale = R::constant(fraction / points as f64);
        for (row, &t) in rows.iter().enumerate() {
            a_matrix[(row, t)] += Complex::new(R::constant(fraction * vm), R::ZERO);
        }
        for s in 0..sets.len() {
            let own: Vec<(usize, usize)> = rows
                .iter()
                .enumerate()
                .filter(|(_, &t)| set_of[t] == s)
                .map(|(row, &t)| (row, t))
                .collect();
            if own.is_empty() {
                continue;
            }
            for u in 0..sets.len() {
                self.ctx.check_cancelled()?;
                let columns: Vec<usize> = (0..terms.len()).filter(|&c| set_of[c] == u).collect();
                let q: [f64; 3] = std::array::from_fn(|i| {
                    mesh.points[sets[s].0].fraction[i] - mesh.points[sets[u].0].fraction[i]
                });
                let (q, at_gamma) = reduced(q);
                let wave = (!at_gamma).then(|| self.exchange_wave(omega, q));
                for exchange_b in [false, true] {
                    if exchange_b && tda {
                        continue;
                    }
                    // The densities `conj(psi_x k') psi_i k` of the potentials: `x` the
                    // occupied band of the column for `A`, its virtual band for `B`.
                    let other = |c: usize| if exchange_b { terms[c].a } else { terms[c].i };
                    let mut list: Vec<(usize, usize)> = own
                        .iter()
                        .flat_map(|&(_, t)| columns.iter().map(move |&c| (other(c), terms[t].i)))
                        .collect();
                    list.sort_unstable();
                    list.dedup();
                    if list.is_empty() {
                        continue;
                    }
                    let mut re = DMatrix::<R>::zeros(list.len(), n);
                    let mut im = DMatrix::<R>::zeros(list.len(), n);
                    for (l, &(x, i)) in list.iter().enumerate() {
                        for g in 0..n {
                            (re[(l, g)], im[(l, g)]) = pair(u, x, s, i, g);
                        }
                    }
                    let (vre, vim) = match wave.as_deref() {
                        Some(wave) => es.mean_wave(&self.grid, wave, (&re, &im))?,
                        None => (
                            es.mean_potential_many(&self.grid, &re)?,
                            es.mean_potential_many(&self.grid, &im)?,
                        ),
                    };
                    for &(row, t) in &own {
                        for &c in &columns {
                            if terms[c].channel != terms[t].channel {
                                continue;
                            }
                            let l = list
                                .binary_search(&(other(c), terms[t].i))
                                .map_err(|_| invalid("a pair of the response was not listed"))?;
                            let ket = if exchange_b { terms[c].i } else { terms[c].a };
                            let (mut vr, mut vi) = (R::ZERO, R::ZERO);
                            for g in 0..n {
                                let (xr, xi) = pair(s, terms[t].a, u, ket, g);
                                let w = self.weight[g];
                                vr += w * (xr * vre[(l, g)] - xi * vim[(l, g)]);
                                vi += w * (xr * vim[(l, g)] + xi * vre[(l, g)]);
                            }
                            let value = Complex::new(scale * vr, scale * vi);
                            if exchange_b {
                                b_matrix[(row, c)] -= value;
                            } else {
                                a_matrix[(row, c)] -= value;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The exchange matrices of every block (on the basis, `nc m x nc m`) and the exchange energy
    /// of the exact exchange on the whole k mesh: blocks are channel-major over the irreducible
    /// points; `coefficients` of a spinor have `2 m` rows.
    pub(super) fn exact_exchange_mesh(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        degeneracy: f64,
    ) -> Result<(Vec<Matrix<R>>, R)> {
        let mesh = self.pair_mesh()?;
        let nk = self.kpoints.len();
        let m = self.m();
        let dim = coefficients[0].nrows();
        let nc = dim / m;
        let channels = coefficients.len() / nk;
        // A screened kernel is integrable: no neutralizing background, no isolated-hole term.
        let vm = if omega > 0. { 0. } else { mesh.hole.0 };
        let frac = R::constant(fraction);
        let deg = R::constant(degeneracy);
        let es = self.exchange_es(omega);
        let waves = self.pair_waves(mesh);
        // The basis at every irreducible point (`m x points`).
        let bra: Vec<Planes<R>> = mesh
            .little
            .iter()
            .map(|little| {
                let bloch = mesh.table.full(&self.ctx, &self.grid, little.at);
                let im = bloch
                    .value
                    .im
                    .clone()
                    .unwrap_or_else(|| DMatrix::zeros(m, self.grid.len()));
                (bloch.value.re.clone(), im)
            })
            .collect();
        let mut matrices: Vec<Matrix<R>> = vec![];
        let mut energy = R::ZERO;
        for channel in 0..channels {
            let blocks = channel * nk..(channel + 1) * nk;
            let (ket, filled) = self.pair_kets(
                mesh,
                &coefficients[blocks.clone()],
                &occupations[blocks],
                nc,
            )?;
            let mut ops: Vec<Matrix<R>> = (0..nk).map(|_| Matrix::<R>::zeros(dim, dim)).collect();
            for (q, pairs) in &waves {
                self.ctx.check_cancelled()?;
                let mut items = vec![];
                for &(r, j, size) in pairs {
                    let share = R::constant(mesh.points[j].weight * size as f64);
                    for (band, &occupation) in filled[j].iter().enumerate() {
                        items.push((r, j, band, frac * share * occupation / deg));
                    }
                }
                if items.is_empty() {
                    continue;
                }
                let wave = q.map(|q| self.exchange_wave(omega, q));
                self.exact_exchange_group((es, wave.as_deref()), &bra, &ket, &items, &mut ops)?;
            }
            for k in 0..nk {
                let b = channel * nk + k;
                let group = &mesh.little[k].group;
                let mut op = Matrix::<R>::zeros(dim, dim);
                for &e in group {
                    op += self.carried_operator(k, e, &ops[k], nc);
                }
                op *= Complex::new(R::constant(1. / group.len() as f64), R::ZERO);
                // The potential of an isolated hole of the supercell: a constant per unit
                // overlap of the occupied band.
                let used = self.used_bands(&occupations[b]);
                let one = self.one_body(k).0;
                let s = if nc == 1 { one.clone() } else { doubled(one) };
                let c = &coefficients[b];
                for &a in &used {
                    let sc = &s * c.column(a);
                    op += &sc
                        * sc.adjoint()
                        * Complex::new(frac * R::constant(vm) * occupations[b][a] / deg, R::ZERO);
                }
                let hermitian =
                    (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
                let wk = R::constant(self.kpoints[k].weight);
                for &i in &used {
                    let ci = c.column(i);
                    energy += wk
                        * R::constant(0.5)
                        * occupations[b][i]
                        * (ci.adjoint() * &hermitian * ci)[(0, 0)].re;
                }
                matrices.push(hermitian);
            }
        }
        Ok((matrices, energy))
    }

    /// The terms of the gradient of the exact exchange on the k mesh of a converged state: the
    /// action on the bands of every block (per spin component), the energy density, the per-atom
    /// fields of the pair potentials and the strain derivative of the kernel. The `k'` points are
    /// reduced by the little group of each `k`; the group average of the caller completes every
    /// sum, so the sweep must visit every point of the grid.
    pub(super) fn exact_terms_mesh(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega, degeneracy): (f64, f64, f64),
        stress: bool,
    ) -> Result<Terms<R>> {
        let mesh = self.pair_mesh()?;
        let nk = self.kpoints.len();
        let m = self.m();
        let n = self.grid.len();
        let nc = coefficients[0].nrows() / m;
        let channels = coefficients.len() / nk;
        let atoms = self.grid.rules.len();
        let frac = R::constant(fraction);
        let deg = R::constant(degeneracy);
        let half = R::constant(0.5);
        let es = self.exchange_es(omega);
        let (vm, vir1) = if omega > 0. {
            (0., [[0.; 3]; 3])
        } else {
            mesh.hole
        };
        let waves = self.pair_waves(mesh);
        let used: Vec<Vec<usize>> = occupations.iter().map(|o| self.used_bands(o)).collect();
        // The bands in use of every block at the grid points.
        let bands: Vec<Vec<Planes<R>>> = coefficients
            .iter()
            .enumerate()
            .map(|(b, c)| {
                let cu = c.select_columns(&used[b]);
                self.values_at(mesh, mesh.little[b % nk].at, &cu, nc)
            })
            .collect();
        let mut density = vec![R::ZERO; n];
        let mut field = vec![vec![[R::ZERO; 3]; n]; atoms];
        let mut virial = [[R::ZERO; 3]; 3];
        let mut action: Vec<Planes<R>> = (0..coefficients.len() * nc)
            .map(|i| {
                let nu = used[i / nc].len();
                (DMatrix::zeros(n, nu), DMatrix::zeros(n, nu))
            })
            .collect();
        for channel in 0..channels {
            let blocks = channel * nk..(channel + 1) * nk;
            let (ket, filled) = self.pair_kets(
                mesh,
                &coefficients[blocks.clone()],
                &occupations[blocks],
                nc,
            )?;
            for (q, pairs) in &waves {
                let wave = q.map(|q| self.exchange_wave(omega, q));
                // One row per pair density `conj(psi_j) psi_i` of this wave vector: the block and
                // band of `i`, the mesh point and band of `j`, the weight of `j` and the weight
                // of the pair energy.
                let mut rows: Vec<(usize, usize, usize, usize, R, R)> = vec![];
                for &(r, j, size) in pairs {
                    let block = channel * nk + r;
                    let share = R::constant(mesh.points[j].weight * size as f64);
                    let wk = R::constant(self.kpoints[r].weight);
                    for (band, &occupation) in filled[j].iter().enumerate() {
                        let n_j = share * occupation / deg;
                        for (i, &own) in used[block].iter().enumerate() {
                            let gamma = -frac * wk * occupations[block][own] * n_j;
                            rows.push((block, i, j, band, n_j, gamma));
                        }
                    }
                }
                for chunk in rows.chunks(PAIRS) {
                    self.ctx.check_cancelled()?;
                    let p = chunk.len();
                    // rho = sum_s conj(psi_js) psi_is (`pairs x points`).
                    let mut re = DMatrix::<R>::zeros(p, n);
                    let mut im = DMatrix::<R>::zeros(p, n);
                    for (row, &(block, i, j, band, _, _)) in chunk.iter().enumerate() {
                        for s in 0..nc {
                            let (bra_re, bra_im) = &bands[block][s];
                            let (ket_re, ket_im) = &ket[j][s];
                            for g in 0..n {
                                let (xr, xi) = (ket_re[(g, band)], ket_im[(g, band)]);
                                re[(row, g)] += xr * bra_re[(g, i)] + xi * bra_im[(g, i)];
                                im[(row, g)] += xr * bra_im[(g, i)] - xi * bra_re[(g, i)];
                            }
                        }
                    }
                    es.exchange_points
                        .fetch_add(re.len(), std::sync::atomic::Ordering::Relaxed);
                    // The pair densities of a band with itself are real: no imaginary map.
                    let real = wave.is_none() && im.iter().all(|v| v.mag() <= R::constant(1e-9));
                    let (vre, vim) = match wave.as_deref() {
                        Some(wave) => es.mean_wave(&self.grid, wave, (&re, &im))?,
                        None => (
                            es.mean_potential_many(&self.grid, &re)?,
                            if real {
                                DMatrix::zeros(p, n)
                            } else {
                                es.mean_potential_many(&self.grid, &im)?
                            },
                        ),
                    };
                    for (row, &(block, i, j, band, n_j, gamma)) in chunk.iter().enumerate() {
                        for s in 0..nc {
                            let (ket_re, ket_im) = &ket[j][s];
                            let (ar, ai) = &mut action[block * nc + s];
                            for g in 0..n {
                                let (xr, xi) = (ket_re[(g, band)], ket_im[(g, band)]);
                                let (yr, yi) = (vre[(row, g)], vim[(row, g)]);
                                ar[(g, i)] -= frac * n_j * (xr * yr - xi * yi);
                                ai[(g, i)] -= frac * n_j * (xr * yi + xi * yr);
                            }
                        }
                        for g in 0..n {
                            density[g] += gamma
                                * (re[(row, g)] * vre[(row, g)] + im[(row, g)] * vim[(row, g)]);
                        }
                    }
                    let weighted = |v: &DMatrix<R>| {
                        DMatrix::from_fn(p, n, |row, g| chunk[row].5 * v[(row, g)])
                    };
                    let (wre, wim) = (weighted(&re), weighted(&im));
                    // The weights are the densities times a factor per pair, so the field and
                    // the strain derivative come from one pass over the images.
                    let scale: Vec<R> = chunk.iter().map(|row| row.5).collect();
                    let none = [[R::ZERO; 3]; 3];
                    let contracted = match wave.as_deref() {
                        Some(wave) => {
                            let (rho, y) = ((&re, &im), (&wre, &wim));
                            vec![if stress {
                                es.fields_virial_wave(&self.grid, wave, rho, y, &scale)
                            } else {
                                (es.fields_contract_wave(&self.grid, wave, rho, y), none)
                            }]
                        }
                        None => {
                            let one = |x: &DMatrix<R>, y: &DMatrix<R>| {
                                if stress {
                                    es.fields_virial_scaled(&self.grid, x, y, &scale)
                                } else {
                                    (es.fields_contract_many(&self.grid, x, y, None), none)
                                }
                            };
                            let mut parts = vec![one(&re, &wre)];
                            if !real {
                                parts.push(one(&im, &wim));
                            }
                            parts
                        }
                    };
                    for (part, tensor) in &contracted {
                        for a in 0..atoms {
                            for g in 0..n {
                                for k in 0..3 {
                                    field[a][g][k] += part[a][g][k];
                                }
                            }
                        }
                        for a in 0..3 {
                            for b in 0..3 {
                                virial[a][b] += half * tensor[a][b];
                            }
                        }
                    }
                }
            }
        }
        // The isolated-hole constant: a potential v_M per unit overlap of every occupied band.
        for (b, occupation) in occupations.iter().enumerate() {
            let wk = R::constant(self.kpoints[b % nk].weight);
            for (i, &band) in used[b].iter().enumerate() {
                let f = occupation[band];
                let weight = frac * R::constant(vm) * f / deg;
                for s in 0..nc {
                    let (pr, pi) = &bands[b][s];
                    let (ar, ai) = &mut action[b * nc + s];
                    for g in 0..n {
                        ar[(g, i)] += weight * pr[(g, i)];
                        ai[(g, i)] += weight * pi[(g, i)];
                        density[g] +=
                            wk * f * weight * (pr[(g, i)] * pr[(g, i)] + pi[(g, i)] * pi[(g, i)]);
                    }
                }
                if stress {
                    for p in 0..3 {
                        for q in 0..3 {
                            virial[p][q] += wk * f * frac * (f / deg) * R::constant(vir1[p][q]);
                        }
                    }
                }
            }
        }
        Ok(Terms {
            action,
            density,
            field,
            virial,
            direct: vec![[R::ZERO; 3]; atoms],
            direct_virial: [[R::ZERO; 3]; 3],
            ao: None,
            ao_im: None,
        })
    }
}
