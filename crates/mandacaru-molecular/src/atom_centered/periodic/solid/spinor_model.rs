//! The second-quantized model of a converged spinor (generalized Hartree-Fock, spin-orbit) crystal
//! state at Gamma and the analytic force of a variational state on it: the two-component form of
//! [`super::model`] and [`super::variational`].
//!
//! The model orbitals are the `2M` spinors of the reference in the slot order of a spinor model:
//! the Kramers pair `k` (the consecutive levels `2k`, `2k + 1`) holds the slots `k` and `M + k`.
//! The one-body part carries the spin-orbit term, the two-body tensor the spin-traced pair
//! densities, and the constant is that of the collinear model. Inside an exactly degenerate
//! cluster the frame is deterministic: the periodic operators of the collinear model (which act
//! alike on both spin components) split a cluster of several Kramers pairs, and each pair is then
//! fixed by its spin projection ([`crate::kramers_frame`]).
use super::model::{frame_harmonics, frame_series};
use super::spinor::{assemble, blkdiag};
use super::{FiniteSizeData, Matrix, Solid, SpinorState};
use crate::cholesky_force::{inverse_root_adjoint, spinor_truncation_response, SpinorTruncation};
use crate::double_factorized::pair_eri;
use crate::frame::clusters;
use crate::integrals::{unpack_pair, Eri};
use crate::kramers_frame::fix_pair;
use crate::spinor_factorized::SpinorFactorized;
use crate::variational_gradient::{
    embed_active_state, orbital_response, pair_density_forms, Response, Tensors,
};
use crate::{invalid, real::MolecularReal, transform::Model};
use mandacaru_basis::Basis;
use mandacaru_math::{
    gemm::real_product, linalg::eigen, linalg::real_eigen, product, Context, Result,
};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

/// The spinors of the model: their coefficients over the spin-blocked basis (`2m x 2M`, the model
/// slot order), the Hartree-Fock orbital energies without the isolated-hole constant of the
/// occupied levels, the occupied slots and `S^{1/2}` of the basis.
pub(super) struct Frame<R: MolecularReal> {
    pub(super) coefficients: Matrix<R>,
    pub(super) energies: Vec<R>,
    pub(super) occupied: Vec<bool>,
    pub(super) root: DMatrix<R>,
    pub(super) inverse: DMatrix<R>,
}

/// The two-electron integrals of the cell's Loewdin functions, which a double-factorized spinor
/// model is truncated over.
pub(super) struct Loewdin<R: MolecularReal> {
    /// `<ab|cd> = (ac|bd)`, `m^4`.
    tensor: mandacaru_math::Buffer<Complex<R>>,
    pub(super) factors: Eri<R>,
    /// The spinors of the model over the Loewdin functions (`2m x 2m`, unitary).
    pub(super) spinors: Matrix<R>,
}

/// `(forces, stress, energy of the relaxed densities, stationarity of the reference)`.
pub(crate) type SpinorForces<R> = (Vec<[f64; 3]>, Option<[[f64; 3]; 3]>, R, R);

/// Make the columns `range` of the Loewdin spinors `x` (`2m` rows) exact orthonormal Kramers
/// pairs: column `2k + 1` is the time reversal `(up, down) -> (-conj down, conj up)` of column
/// `2k`. A time-reversal symmetric SCF leaves them so to rounding; in float32 the levels of two
/// doublets a few millihartree apart mix at the noise of the core-sized Fock elements, and
/// replacing one spinor of a pair by the reversal of the other alone would leave the frame not
/// orthonormal. The first column of each pair is the next one (in level order) with at least a
/// quarter of its weight outside the pairs already taken.
pub(crate) fn kramers_orthonormalize<R: MolecularReal>(
    x: &mut Matrix<R>,
    range: std::ops::Range<usize>,
) -> Result<()> {
    let m = x.nrows() / 2;
    let reversed = |v: &DVector<Complex<R>>| {
        DVector::from_fn(2 * m, |i, _| {
            if i < m {
                -v[m + i].conj()
            } else {
                v[i - m].conj()
            }
        })
    };
    let sources: Vec<DVector<Complex<R>>> =
        range.clone().map(|j| x.column(j).into_owned()).collect();
    let mut used = vec![false; sources.len()];
    let mut taken: Vec<DVector<Complex<R>>> = Vec::with_capacity(sources.len());
    let weight = |v: &DVector<Complex<R>>| v.iter().fold(R::ZERO, |a, z| a + z.norm_sqr());
    for pair in 0..sources.len() / 2 {
        let mut best: Option<(usize, R, DVector<Complex<R>>)> = None;
        for (i, source) in sources.iter().enumerate() {
            if used[i] {
                continue;
            }
            let mut v = source.clone();
            for _ in 0..2 {
                for u in &taken {
                    let overlap = u.dotc(&v);
                    v.axpy(-overlap, u, Complex::new(R::ONE, R::ZERO));
                }
            }
            let w = weight(&v);
            if best.as_ref().is_none_or(|b| w > b.1) {
                best = Some((i, w, v));
            }
            if w > R::constant(0.25) {
                break;
            }
        }
        let Some((i, w, mut v)) = best.filter(|b| b.1 > R::constant(1e-6)) else {
            return Err(invalid("the spinor crystal has no Kramers-paired frame"));
        };
        used[i] = true;
        v.unscale_mut(w.root());
        let partner = reversed(&v);
        x.set_column(range.start + 2 * pair, &v);
        x.set_column(range.start + 2 * pair + 1, &partner);
        taken.push(v);
        taken.push(partner);
    }
    Ok(())
}

impl<R: MolecularReal> Solid<R> {
    /// The electron count of a state a spinor quantum model is built on: Gamma, non-magnetic,
    /// closed shell without smearing.
    fn spinor_electrons(&self, state: &SpinorState<R>) -> Result<usize> {
        if self.kpoints.len() != 1 || state.magnetic {
            return Err(invalid(
                "the quantum model of a spin-orbit NAO crystal is built at Gamma on a time-reversal symmetric state (fold the mesh into a supercell; no start moment)",
            ));
        }
        let electrons: R = state.occupations[0].iter().copied().sum();
        let count = electrons.report().round();
        let partial = state.occupations[0].iter().any(|f| {
            let f = f.report();
            f > 1e-6 && (f - 1.).abs() > 1e-6
        });
        if partial || (electrons.report() - count).abs() > 1e-6 || count as usize % 2 != 0 {
            return Err(invalid(
                "the quantum model of a spin-orbit NAO crystal needs a closed-shell solution with an even integer electron count (no smearing)",
            ));
        }
        Ok(count as usize)
    }

    /// The spinors `c` (levels `labels` ascending within the first `electrons` and within the
    /// rest) in the deterministic pair frame: degenerate clusters are split until only Kramers
    /// pairs stay together, each pair fixed and the whole made exact Kramers partners, in the
    /// Loewdin functions of the roots `(S^(1/2), S^(-1/2))` of the spin-blocked overlap.
    pub(super) fn paired_frame(
        &self,
        mut c: Matrix<R>,
        labels: &[R],
        electrons: usize,
        (root_c, inverse_c): (&Matrix<R>, &Matrix<R>),
    ) -> Result<Matrix<R>> {
        let n = c.ncols();
        let found = clusters(
            labels,
            &[(0..electrons).collect(), (electrons..n).collect()],
        )?;
        let mut pairs = vec![];
        for cluster in &found {
            pairs.extend(self.split_spinor_cluster(&mut c, cluster)?);
        }
        let mut lowdin = root_c * &c;
        for pair in pairs {
            fix_pair(&mut lowdin, pair);
        }
        kramers_orthonormalize(&mut lowdin, 0..electrons)?;
        kramers_orthonormalize(&mut lowdin, electrons..n)?;
        Ok(inverse_c * lowdin)
    }

    pub(super) fn spinor_frame(&self, state: &SpinorState<R>) -> Result<Frame<R>> {
        let electrons = self.spinor_electrons(state)?;
        let m = self.m();
        let n = state.coefficients[0].ncols();
        if n % 2 != 0 || electrons > n {
            return Err(invalid("the spinor crystal has no Kramers-paired frame"));
        }
        // S^{1/2} and S^{-1/2} of the (real) Gamma overlap: the spin frame is read in the
        // Loewdin functions.
        let overlap = self.overlap_k(0).map(|z| z.re);
        let (values, vectors) = real_eigen((&overlap + overlap.transpose()) * R::constant(0.5))?;
        let power = |sign: f64| -> DMatrix<R> {
            let scaled = DMatrix::from_fn(m, m, |i, j| {
                let root = values[j].larger(R::ZERO).root();
                let factor = if sign > 0. {
                    root
                } else if root > R::ZERO {
                    R::ONE / root
                } else {
                    R::ZERO
                };
                vectors[(i, j)] * factor
            });
            scaled * vectors.transpose()
        };
        let (root, inverse) = (power(1.), power(-1.));
        let complex = |a: &DMatrix<R>| a.map(|v| Complex::new(v, R::ZERO));
        let (root_c, inverse_c) = (blkdiag(&complex(&root)), blkdiag(&complex(&inverse)));
        let c = self.paired_frame(
            state.coefficients[0].clone(),
            &state.eigenvalues[0],
            electrons,
            (&root_c, &inverse_c),
        )?;
        let half = n / 2;
        // The model slot `j` holds the level `2j` (j < M) or `2 (j - M) + 1`.
        let source = |j: usize| {
            if j < half {
                2 * j
            } else {
                2 * (j - half) + 1
            }
        };
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        Ok(Frame {
            coefficients: Matrix::from_fn(2 * m, n, |i, j| c[(i, source(j))]),
            energies: (0..n)
                .map(|j| {
                    let level = state.eigenvalues[0][source(j)];
                    if source(j) < electrons {
                        level - R::constant(vm)
                    } else {
                        level
                    }
                })
                .collect(),
            occupied: (0..n).map(|j| source(j) < electrons).collect(),
            root,
            inverse,
        })
    }

    /// Turn a degenerate cluster of spinors (columns `cluster` of `c`) by the periodic frame
    /// operators until only Kramers pairs stay together, and return those pairs.
    fn split_spinor_cluster(
        &self,
        c: &mut Matrix<R>,
        cluster: &[usize],
    ) -> Result<Vec<[usize; 2]>> {
        let k = cluster.len();
        let mut groups: Vec<Vec<usize>> = vec![(0..k).collect()];
        let mut turn = Matrix::<R>::identity(k, k);
        if k > 2 {
            let m = self.m();
            let block = Matrix::from_fn(2 * m, k, |i, j| c[(i, cluster[j])]);
            let bands: Vec<_> = (0..2)
                .map(|s| {
                    self.bloch_k(0)
                        .value
                        .bands(&block.rows(s * m, m).into_owned())
                })
                .collect();
            let points = self.grid.len();
            let resolution = R::constant(if std::mem::size_of::<R>() == 4 {
                1e-3
            } else {
                1e-6
            });
            let angles = self.frame_angles()?;
            for values in frame_harmonics(&angles)
                .into_iter()
                .chain(frame_series(&angles))
            {
                let weight: Vec<R> = (0..points)
                    .map(|g| self.weight[g] * R::constant(values[g]))
                    .collect();
                let mut q = Matrix::<R>::zeros(k, k);
                for (re, im) in &bands {
                    let weighted =
                        |x: &DMatrix<R>| DMatrix::from_fn(points, k, |g, j| x[(g, j)] * weight[g]);
                    let (wr, wi) = (weighted(re), weighted(im));
                    let real = re.transpose() * &wr + im.transpose() * &wi;
                    let imag = re.transpose() * &wi - im.transpose() * &wr;
                    q += Matrix::from_fn(k, k, |i, j| Complex::new(real[(i, j)], imag[(i, j)]));
                }
                let scale = q.iter().fold(R::ONE, |a, v| a.larger(v.re.hyp(v.im)));
                let gap = resolution * scale;
                let mut next = vec![];
                for group in groups {
                    if group.len() <= 2 {
                        next.push(group);
                        continue;
                    }
                    let sub = Matrix::from_fn(k, group.len(), |r, j| turn[(r, group[j])]);
                    let projected = sub.adjoint() * &q * &sub;
                    let (levels, rotation) = eigen(
                        (&projected + projected.adjoint())
                            .map(|z| z * Complex::new(R::constant(0.5), R::ZERO)),
                    )?;
                    let turned = &sub * &rotation;
                    for (j, &column) in group.iter().enumerate() {
                        turn.set_column(column, &turned.column(j));
                    }
                    let mut start = 0;
                    for j in 1..=group.len() {
                        if j == group.len() || levels[j] - levels[j - 1] >= gap {
                            next.push(group[start..j].to_vec());
                            start = j;
                        }
                    }
                }
                groups = next;
                if groups.iter().all(|g| g.len() <= 2) {
                    break;
                }
            }
            let turned = block * &turn;
            for (j, &column) in cluster.iter().enumerate() {
                c.set_column(column, &turned.column(j));
            }
        }
        Ok(groups
            .iter()
            .filter(|g| g.len() == 2)
            .map(|g| [cluster[g[0]], cluster[g[1]]])
            .collect())
    }

    /// The one-body operator of the spinor crystal at Gamma on the spin-blocked basis.
    pub(super) fn spinor_one_body(&self, basis: &Basis) -> Matrix<R> {
        let m = self.m();
        let channels = self.spin_orbit_channels(basis);
        let c = &channels[0];
        let zero = Matrix::<R>::zeros(m, m);
        blkdiag(&(&self.kinetic[0] + &self.nuclear[0]))
            + assemble(&[zero, c[0].clone(), c[1].clone(), c[2].clone()])
    }

    /// The values at the grid points of the orbitals `c` over the basis, one table per spin
    /// component: `c` has `m` rows, or `2m` for spin-blocked spinors.
    pub(super) fn spin_bands(&self, c: &Matrix<R>) -> Vec<(DMatrix<R>, DMatrix<R>)> {
        let m = self.m();
        (0..c.nrows() / m)
            .map(|s| self.bloch_k(0).value.bands(&c.rows(s * m, m).into_owned()))
            .collect()
    }

    /// [`Solid::pair_tensor`] of spinors (`2m x N`): the pair densities are summed over the two
    /// spin components, and the potentials of a batch of pairs are contracted with all the pair
    /// densities of one orbital by matrix products.
    pub(super) fn spinor_pair_tensor(
        &self,
        ctx: &Context,
        c: &Matrix<R>,
    ) -> Result<mandacaru_math::Buffer<Complex<R>>> {
        const BATCH: usize = 64;
        let (orbitals, points) = (c.ncols(), self.grid.len());
        let _memory = ctx.reserve(product(&[
            points,
            4 * orbitals + 2 * BATCH,
            std::mem::size_of::<R>(),
        ])?)?;
        let bands = self.spin_bands(c);
        // The imaginary part of a pair density below this is noise, and zero: in the density as in
        // its potential, and alike for the pair and its conjugate, so the tensor keeps the
        // exchange symmetry `(pr|qs) = (qs|pr)` that the frozen core's one-body term needs.
        let small = R::constant(1e-9);
        // conj(psi_p) psi_r at the points, for the listed pairs.
        let densities = |pairs: &[(usize, usize)]| -> (DMatrix<R>, DMatrix<R>) {
            let mut re = DMatrix::<R>::zeros(points, pairs.len());
            let mut im = DMatrix::<R>::zeros(points, pairs.len());
            for (pr, pi) in &bands {
                for (k, &(p, r)) in pairs.iter().enumerate() {
                    for g in 0..points {
                        re[(g, k)] += pr[(g, p)] * pr[(g, r)] + pi[(g, p)] * pi[(g, r)];
                        im[(g, k)] += pr[(g, p)] * pi[(g, r)] - pi[(g, p)] * pr[(g, r)];
                    }
                }
            }
            for mut column in im.column_iter_mut() {
                if !column.iter().any(|v| v.mag() > small) {
                    column.fill(R::ZERO);
                }
            }
            (re, im)
        };
        let half = R::constant(0.5);
        let mean = |x: &[R]| -> Result<Vec<R>> {
            let v = self.es.hartree(&self.grid, x)?;
            let u = self.es.hartree_adjoint(&self.grid, x)?;
            Ok(v.iter()
                .zip(&u)
                .enumerate()
                .map(|(g, (a, b))| (*a + *b) * half * self.weight[g])
                .collect())
        };
        let mut two = ctx.allocate::<Complex<R>>(product(&[orbitals; 4])?)?;
        let at = |p: usize, q: usize, r: usize, s: usize| {
            ((p * orbitals + q) * orbitals + r) * orbitals + s
        };
        let pairs: Vec<(usize, usize)> = (0..orbitals)
            .flat_map(|q| (q..orbitals).map(move |s| (q, s)))
            .collect();
        for batch in pairs.chunks(BATCH) {
            ctx.check_cancelled()?;
            let (re, im) = densities(batch);
            let mut vr = DMatrix::<R>::zeros(points, batch.len());
            let mut vi = DMatrix::<R>::zeros(points, batch.len());
            for k in 0..batch.len() {
                let column: Vec<R> = re.column(k).iter().copied().collect();
                vr.column_mut(k).copy_from_slice(&mean(&column)?);
                if im.column(k).iter().any(|v| v.mag() > small) {
                    let column: Vec<R> = im.column(k).iter().copied().collect();
                    vi.column_mut(k).copy_from_slice(&mean(&column)?);
                }
            }
            for p in 0..orbitals {
                let row: Vec<(usize, usize)> = (0..orbitals).map(|r| (p, r)).collect();
                let (dr, di) = densities(&row);
                let (dr, di) = (dr.transpose(), di.transpose());
                let rr = real_product(&dr, &vr);
                let ii = real_product(&di, &vi);
                let ri = real_product(&dr, &vi);
                let ir = real_product(&di, &vr);
                let values = two.as_mut_slice();
                for (k, &(q, s)) in batch.iter().enumerate() {
                    for r in 0..orbitals {
                        // <pq|rs> = (pr|qs), and <ps|rq> = (pr|sq) of the conjugate density.
                        values[at(p, q, r, s)] =
                            Complex::new(rr[(r, k)] - ii[(r, k)], ri[(r, k)] + ir[(r, k)]);
                        if s != q {
                            values[at(p, s, r, q)] =
                                Complex::new(rr[(r, k)] + ii[(r, k)], ir[(r, k)] - ri[(r, k)]);
                        }
                    }
                }
            }
        }
        Ok(two)
    }

    /// `<q b|c e> = (qc|be)` with `q` any spinor of `c` and `b`, `c`, `e` the spinors `used`
    /// (`n t^3`, `q` slowest): all a gradient contracts, at the Poisson solves of the used pairs.
    pub(super) fn spinor_pair_tensor_rows(
        &self,
        ctx: &Context,
        c: &Matrix<R>,
        used: &[usize],
    ) -> Result<mandacaru_math::Buffer<Complex<R>>> {
        let (orbitals, t, points) = (c.ncols(), used.len(), self.grid.len());
        let _memory = ctx.reserve(product(&[
            points,
            4 * orbitals + 2 * t * t + 2 * orbitals * t,
            std::mem::size_of::<R>(),
        ])?)?;
        let bands = self.spin_bands(c);
        // As in `spinor_pair_tensor`: an imaginary part below this is zero.
        let small = R::constant(1e-9);
        let densities = |pairs: &[(usize, usize)]| -> (DMatrix<R>, DMatrix<R>) {
            let mut re = DMatrix::<R>::zeros(points, pairs.len());
            let mut im = DMatrix::<R>::zeros(points, pairs.len());
            for (pr, pi) in &bands {
                for (k, &(p, r)) in pairs.iter().enumerate() {
                    for g in 0..points {
                        re[(g, k)] += pr[(g, p)] * pr[(g, r)] + pi[(g, p)] * pi[(g, r)];
                        im[(g, k)] += pr[(g, p)] * pi[(g, r)] - pi[(g, p)] * pr[(g, r)];
                    }
                }
            }
            for mut column in im.column_iter_mut() {
                if !column.iter().any(|v| v.mag() > small) {
                    column.fill(R::ZERO);
                }
            }
            (re, im)
        };
        let half = R::constant(0.5);
        let mean = |x: &[R]| -> Result<Vec<R>> {
            let v = self.es.hartree(&self.grid, x)?;
            let u = self.es.hartree_adjoint(&self.grid, x)?;
            Ok(v.iter()
                .zip(&u)
                .enumerate()
                .map(|(g, (a, b))| (*a + *b) * half * self.weight[g])
                .collect())
        };
        let mut two = ctx.allocate::<Complex<R>>(product(&[orbitals, t, t, t])?)?;
        let at = |q: usize, b: usize, c: usize, e: usize| ((q * t + b) * t + c) * t + e;
        let left: Vec<(usize, usize)> = (0..orbitals)
            .flat_map(|q| used.iter().map(move |&r| (q, r)))
            .collect();
        let (dr, di) = densities(&left);
        let (dr, di) = (dr.transpose(), di.transpose());
        for b in 0..t {
            ctx.check_cancelled()?;
            let batch: Vec<(usize, usize)> = (b..t).map(|e| (used[b], used[e])).collect();
            let (re, im) = densities(&batch);
            let mut vr = DMatrix::<R>::zeros(points, batch.len());
            let mut vi = DMatrix::<R>::zeros(points, batch.len());
            for k in 0..batch.len() {
                let column: Vec<R> = re.column(k).iter().copied().collect();
                vr.column_mut(k).copy_from_slice(&mean(&column)?);
                if im.column(k).iter().any(|v| v.mag() > small) {
                    let column: Vec<R> = im.column(k).iter().copied().collect();
                    vi.column_mut(k).copy_from_slice(&mean(&column)?);
                }
            }
            let rr = real_product(&dr, &vr);
            let ii = real_product(&di, &vi);
            let ri = real_product(&dr, &vi);
            let ir = real_product(&di, &vr);
            let values = two.as_mut_slice();
            for (k, e) in (b..t).enumerate() {
                for q in 0..orbitals {
                    for r in 0..t {
                        let row = q * t + r;
                        values[at(q, b, r, e)] =
                            Complex::new(rr[(row, k)] - ii[(row, k)], ri[(row, k)] + ir[(row, k)]);
                        if e != b {
                            values[at(q, e, r, b)] = Complex::new(
                                rr[(row, k)] + ii[(row, k)],
                                ir[(row, k)] - ri[(row, k)],
                            );
                        }
                    }
                }
            }
        }
        Ok(two)
    }

    fn spinor_model_of(&self, ctx: &Context, basis: &Basis, frame: &Frame<R>) -> Result<Model<R>> {
        self.spinor_model_from(ctx, frame, &self.spinor_one_body(basis), R::ZERO)
    }

    /// The spinor model of the spinors of `frame` with the one-body operator `one_body` (spin-
    /// blocked basis) and `extra` added to the constant.
    pub(super) fn spinor_model_from(
        &self,
        ctx: &Context,
        frame: &Frame<R>,
        one_body: &Matrix<R>,
        extra: R,
    ) -> Result<Model<R>> {
        let c = &frame.coefficients;
        let n = c.ncols();
        let electrons = frame.occupied.iter().filter(|&&o| o).count();
        let h = c.adjoint() * one_body * c;
        let mut one = ctx.allocate::<Complex<R>>(product(&[n, n])?)?;
        for p in 0..n {
            for q in 0..n {
                one.as_mut_slice()[p * n + q] =
                    (h[(p, q)] + h[(q, p)].conj()) * Complex::new(R::constant(0.5), R::ZERO);
            }
        }
        let two = if self.fit_coulomb {
            self.fitted_pair_tensor(ctx, c)?
        } else {
            self.spinor_pair_tensor(ctx, c)?
        };
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let constant = R::constant(self.es.nuclear_repulsion + vm * electrons as f64 / 2.);
        let constant = if extra == R::ZERO {
            constant
        } else {
            constant + extra
        };
        Model::new(
            ctx,
            n / 2,
            [electrons / 2, electrons / 2],
            one,
            two,
            constant,
            true,
        )
    }

    /// The spinor model of every spinor of `state` (a Gamma, time-reversal symmetric,
    /// closed-shell solution).
    pub(crate) fn spinor_model(
        &self,
        ctx: &Context,
        basis: &Basis,
        state: &SpinorState<R>,
    ) -> Result<Model<R>> {
        let frame = self.spinor_frame(state)?;
        self.spinor_model_of(ctx, basis, &frame)
    }

    pub(super) fn loewdin(&self, ctx: &Context, frame: &Frame<R>) -> Result<Loewdin<R>> {
        let m = self.m();
        let functions: Matrix<R> = frame.inverse.map(|v| Complex::new(v, R::ZERO));
        let tensor = self.pair_tensor(ctx, &functions)?;
        // `(pr|qs) = <pq|rs>`.
        let factors = pair_eri(ctx, m, |p, r, q, s| {
            tensor.as_slice()[((p * m + q) * m + r) * m + s].re
        })?;
        let root = frame.root.map(|v| Complex::new(v, R::ZERO));
        let spinors = blkdiag(&root) * &frame.coefficients;
        Ok(Loewdin {
            tensor,
            factors,
            spinors,
        })
    }

    /// [`Self::spinor_model`] with its two-body part double-factorized at `truncation` Hartree
    /// over the active Kramers pairs of `active` (the JSON of the `active_space` option; every
    /// pair without it): the leaves of the active spinors truncated, the frozen core folded in
    /// from the whole leaves ([`SpinorFactorized::from_eri`]).
    pub(crate) fn spinor_factorized_model(
        &self,
        ctx: &Context,
        basis: &Basis,
        state: &SpinorState<R>,
        active: Option<&str>,
        truncation: f64,
    ) -> Result<Model<R>> {
        let frame = self.spinor_frame(state)?;
        self.spinor_factorized_of(
            ctx,
            &frame,
            (&self.spinor_one_body(basis), R::ZERO),
            (None, active),
            truncation,
        )
    }

    /// The double-factorized spinor model of the spinors of `frame`, with the one-body operator
    /// and the constant added, `active.0` then `active.1` applied as active spaces.
    pub(super) fn spinor_factorized_of(
        &self,
        ctx: &Context,
        frame: &Frame<R>,
        (one_body, extra): (&Matrix<R>, R),
        active: (Option<&str>, Option<&str>),
        truncation: f64,
    ) -> Result<Model<R>> {
        let mut dense = self.spinor_model_from(ctx, frame, one_body, extra)?;
        for specification in [active.0, active.1].into_iter().flatten() {
            dense = dense.with_active_space(ctx, specification)?;
        }
        let parts = self.loewdin(ctx, frame)?;
        let (core, kept) = (&dense.frozen_indices, &dense.orbital_indices);
        let columns: Vec<usize> = core.iter().chain(kept).copied().collect();
        let orbitals = DMatrix::from_fn(parts.spinors.nrows(), columns.len(), |r, c| {
            parts.spinors[(r, columns[c])]
        });
        let (factorized, terms) =
            SpinorFactorized::from_eri(ctx, &parts.factors, &orbitals, core.len(), truncation)?;
        let c = &frame.coefficients;
        let h = c.adjoint() * one_body * c;
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let h = (&h + h.adjoint()) * half;
        let size = kept.len();
        let mut one = ctx.allocate::<Complex<R>>(product(&[size, size])?)?;
        for (p, &a) in kept.iter().enumerate() {
            for (q, &b) in kept.iter().enumerate() {
                one.as_mut_slice()[p * size + q] = h[(a, b)] + terms.one[p * size + q];
            }
        }
        let electrons = frame.occupied.iter().filter(|&&o| o).count();
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let mut constant =
            R::constant(self.es.nuclear_repulsion + vm * electrons as f64 / 2.) + terms.constant;
        if extra != R::ZERO {
            constant += extra;
        }
        constant += core.iter().map(|&i| h[(i, i)].re).sum::<R>();
        let rest = electrons - core.len();
        let mut model = Model::spinor_double_factorized(
            ctx,
            [rest.div_ceil(2), rest / 2],
            one,
            factorized,
            constant,
        )?;
        model.orbital_indices = dense.orbital_indices.clone();
        model.frozen_indices = dense.frozen_indices.clone();
        model.frame_adapted = dense.frame_adapted;
        model.unframed_levels = dense.unframed_levels.clone();
        Ok(model)
    }

    /// What the pivot side of a truncated model's derivative adds: the pair density of the basis
    /// functions (in the layout of [`pair_density_forms`]) whose contraction with the change of
    /// the integrals is that of the truncated leaves, and the change of the energy-weighted
    /// density from the motion of the Loewdin functions the truncation is made over.
    pub(super) fn truncation_densities(
        &self,
        ctx: &Context,
        frame: &Frame<R>,
        parts: &Loewdin<R>,
        response: &SpinorTruncation<R>,
    ) -> Result<(Vec<R>, DMatrix<R>)> {
        let m = self.m();
        let n2 = m * m;
        let _memory = ctx.reserve(product(&[n2, n2, 6 * std::mem::size_of::<R>()])?)?;
        // `dE = <Z, dW[:, S]> - <C, dW[S, S]>`, `W` the pair matrix `(ab|cd)` and `S` the pivots.
        let pivots: Vec<usize> = response
            .plan
            .pivots
            .iter()
            .map(|&s| {
                let (p, r) = unpack_pair(s);
                p * m + r
            })
            .collect();
        let mut delta = DMatrix::<R>::zeros(n2, n2);
        for (s, &column) in pivots.iter().enumerate() {
            for x in 0..n2 {
                delta[(x, column)] += response.z[(x, s)];
            }
            for (t, &other) in pivots.iter().enumerate() {
                delta[(column, other)] -= response.c[(s, t)];
            }
        }
        // Averaged over the eight permutations under which the integrals are invariant.
        let flip = |x: usize| (x % m) * m + x / m;
        let eighth = R::constant(0.125);
        let symmetric = DMatrix::from_fn(n2, n2, |x, y| {
            let mut sum = R::ZERO;
            for (a, b) in [(x, y), (flip(x), y), (x, flip(y)), (flip(x), flip(y))] {
                sum += delta[(a, b)] + delta[(b, a)];
            }
            sum * eighth
        });
        // At fixed orbital coefficients the leaves move with the integrals of the basis
        // functions and with the Loewdin pairs of the pivots, `X = S^{-1/2}` (the other Loewdin
        // slots cancel against the orbitals' coefficients over them). With
        // `h_s = Z[:, s] - sum_t (C_st + C_ts) e_t` and `P_s[cd] = sum_x h_s[x] (x|cd)`, the
        // pivot `s = (ab)` gives `dE / dX[:, a] += S^{1/2} P_s[:, b]` and the same with `a`
        // and `b` swapped.
        let pairs = DMatrix::from_fn(n2, n2, |x, y| {
            let (a, b, c, d) = (x / m, x % m, y / m, y % m);
            parts.tensor.as_slice()[((a * m + c) * m + b) * m + d].re
        });
        let mut rows = DMatrix::<R>::zeros(n2, pivots.len());
        for (s, _) in pivots.iter().enumerate() {
            for x in 0..n2 {
                rows[(x, s)] = response.z[(x, s)];
            }
            for (t, &other) in pivots.iter().enumerate() {
                rows[(other, s)] -= response.c[(s, t)] + response.c[(t, s)];
            }
        }
        let contracted = pairs.tr_mul(&rows);
        let mut gradient = DMatrix::<R>::zeros(m, m);
        for (s, &column) in pivots.iter().enumerate() {
            let (a, b) = (column / m, column % m);
            for e in 0..m {
                let toward_a = contracted[(e * m + b, s)];
                let toward_b = contracted[(a * m + e, s)];
                gradient[(e, a)] += toward_a;
                gradient[(e, b)] += toward_b;
            }
        }
        let frame_gradient = &frame.root * &gradient;
        let overlap = &frame.root * &frame.root;
        let weighted = -inverse_root_adjoint(&overlap, &frame_gradient)?;
        // The pair density over the basis functions, `G' = (X x X) 2 delta (X x X)^T`.
        let x = &frame.inverse;
        let two_index =
            DMatrix::from_fn(n2, n2, |ab, cd| x[(ab / m, cd / m)] * x[(ab % m, cd % m)]);
        let forms = (&two_index * &symmetric * two_index.transpose()) * R::constant(2.);
        let mut out = vec![R::ZERO; m.pow(4)];
        for a in 0..m {
            for b in 0..m {
                for c in 0..m {
                    for d in 0..m {
                        out[((a * m + c) * m + b) * m + d] = forms[(a * m + b, c * m + d)];
                    }
                }
            }
        }
        Ok((out, weighted))
    }

    /// The finite-size view of the spinor model of `state`: the Loewdin functions of the cell, their
    /// integrals and the spinors over them.
    pub(crate) fn spinor_finite_size_data(
        &self,
        ctx: &Context,
        state: &SpinorState<R>,
        (positions, basis): (&[[f64; 3]], &Basis),
    ) -> Result<FiniteSizeData<R>> {
        let frame = self.spinor_frame(state)?;
        let c: Matrix<R> = frame.inverse.map(|v| Complex::new(v, R::ZERO));
        let dense = self.pair_tensor(ctx, &c)?;
        let mut two = ctx.allocate::<R>(dense.as_slice().len())?;
        for (out, value) in two.as_mut_slice().iter_mut().zip(dense.as_slice()) {
            *out = value.re;
        }
        let root = frame.root.map(|v| Complex::new(v, R::ZERO));
        let spinors = blkdiag(&root) * &frame.coefficients;
        self.finite_size_view(ctx, c, two, Some(spinors), (positions, basis))
    }

    /// The force (Hartree/Bohr) on the atoms of a variational state of the spinor model at Gamma
    /// from its density matrices `active_one` (`N x N`) and `active_two` (`N^4`) over the model's
    /// active spinor slots (the Hermitian parts), `orbitals` the frozen and active slots of its
    /// model: the densities are relaxed for the response of the spinors (one coupled-perturbed
    /// solve) and differentiated on the atom-centered grid, the spin-orbit term included.
    pub(crate) fn relaxed_spinor_forces(
        &self,
        ctx: &Context,
        basis: &Basis,
        state: &SpinorState<R>,
        orbitals: (&[usize], &[usize]),
        densities: (&[Complex<R>], &[Complex<R>]),
        factorized: Option<&SpinorFactorized<R>>,
        stress: bool,
    ) -> Result<SpinorForces<R>> {
        let frame = self.spinor_frame(state)?;
        let model = self.spinor_model_of(ctx, basis, &frame)?;
        let n = frame.coefficients.ncols();
        let (frozen, active) = orbitals;
        let size = active.len();
        if densities.0.len() != size * size || densities.1.len() != size.pow(4) {
            return Err(invalid(
                "the spinor densities must be N^2 and N^4 over the model's spinors",
            ));
        }
        let _memory = ctx.reserve(product(&[n, n, n, n, 16 * 12])?)?;
        let mut part = Model::canonical_view(ctx, n / 2, model.particles)?;
        part.spinor = true;
        part.orbital_indices = active.to_vec();
        part.frozen_indices = frozen.to_vec();
        let (one, two) = embed_active_state(&part, n, densities.0, densities.1)?;
        let g = model.dense_two(ctx, "the analytic spinor variational force")?;
        let tensors = Tensors {
            n,
            h: Matrix::from_row_slice(n, n, model.one.as_slice()),
            g: &g,
        };
        let lowdin = {
            let root = frame.root.map(|v| Complex::new(v, R::ZERO));
            blkdiag(&root) * &frame.coefficients
        };
        // A truncated double factorization adds the response of its leaves (an untruncated one
        // is the dense Hamiltonian).
        let truncation = match factorized.filter(|f| f.truncation > 0.) {
            Some(df) if densities.1.iter().any(|v| *v != Complex::<R>::default()) => {
                let parts = self.loewdin(ctx, &frame)?;
                let response = spinor_truncation_response(
                    ctx,
                    &parts.factors,
                    df,
                    &parts.spinors,
                    active,
                    densities.1,
                )?;
                let added = self.truncation_densities(ctx, &frame, &parts, &response)?;
                Some((response, added))
            }
            _ => None,
        };
        let solved = orbital_response(Response {
            tensors: &tensors,
            eps: &frame.energies,
            mask: &frame.occupied,
            orbitals: &lowdin,
            densities: (&one, &two),
            constant: model.constant,
            truncation: truncation.as_ref().map(|t| &t.0),
            bloch_maps: None,
            active_indices: active,
            kohn_sham: None,
            clusters: None,
        })?;
        let c = &frame.coefficients;
        let m = self.m();
        let charge = |x: &Matrix<R>| -> DMatrix<R> {
            let block = DMatrix::from_fn(m, m, |p, q| x[(p, q)].re + x[(m + p, m + q)].re);
            (&block + block.transpose()) * R::constant(0.5)
        };
        let density = c * solved.one_total.transpose() * c.adjoint();
        let weighted = c * &solved.weighted * c.adjoint();
        let added = truncation.as_ref().map(|t| &t.1);
        let mut weighted = charge(&weighted);
        if let Some((_, motion)) = added {
            weighted += motion;
        }
        let pivot_pairs = added.map(|(pairs, _)| pairs.as_slice());
        let forms: Vec<(R, DMatrix<R>)> = pair_density_forms(c, solved.two_total, pivot_pairs)?
            .iter()
            .map(|f| (f.lambda, f.dense()))
            .collect();
        let electrons = frame.occupied.iter().filter(|&&o| o).count();
        let (mut forces, mut sigma) = self.variational_forces(
            basis,
            &charge(&density),
            &weighted,
            &forms,
            stress.then_some(electrons as f64),
        )?;
        let (orbit_forces, orbit_sigma) =
            super::super::spinor_gradient::spin_orbit_derivatives(self, &density, basis, stress)?;
        for (f, o) in forces.iter_mut().zip(&orbit_forces) {
            for k in 0..3 {
                f[k] += o[k];
            }
        }
        if let (Some(total), Some(part)) = (sigma.as_mut(), orbit_sigma) {
            for i in 0..3 {
                for j in 0..3 {
                    total[i][j] += part[i][j];
                }
            }
        }
        Ok((forces, sigma, solved.energy, solved.stationarity))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom_centered::periodic::Cell;
    use crate::atom_centered::Level;
    use mandacaru_math::{Geometry, LengthUnit};

    /// A spinor tensor keeps the exchange symmetry `(pr|qs) = (qs|pr)` when a pair density has an
    /// imaginary part below the noise cutoff: the density and its potential drop it together.
    #[test]
    fn the_spinor_pair_tensor_keeps_exchange_symmetry_with_a_noise_imaginary_part() {
        let ctx = Context::new(Some(2), 2 << 30).unwrap();
        let cell = [[7.6, 0., 0.], [0., 7.6, 0.], [0., 0., 7.6]];
        let numbers = vec![3u8, 1];
        let positions = vec![[2., 2., 2.], [2.2, 2.1, 5.]];
        let geometry = Geometry::new(
            numbers.clone(),
            positions.clone(),
            cell,
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let spec = r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":200,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#;
        let basis = Basis::build(&ctx, &geometry, spec).unwrap();
        let levels: Vec<Level> = numbers
            .iter()
            .map(|&z| Level::preset(0, z).unwrap())
            .collect();
        let solid = Solid::<f64>::new(
            &ctx,
            &basis,
            &Cell::new(cell).unwrap(),
            &numbers,
            &positions,
            &levels,
            [1, 1, 1],
        )
        .unwrap();
        let (m, n) = (solid.m(), 3);
        // Spinors with an imaginary part of the size of the noise a converged state carries.
        let c = DMatrix::from_fn(2 * m, n, |i, j| {
            let (i, j) = (i as f64, j as f64);
            Complex::new((1.3 * i + 0.7 * j).cos(), 1e-10 * (2.1 * i + j + 1.).sin())
        });
        let two = solid.spinor_pair_tensor(&ctx, &c).unwrap();
        let v = two.as_slice();
        let at = |p: usize, q: usize, r: usize, s: usize| v[((p * n + q) * n + r) * n + s];
        let mut largest = 0.0f64;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let d = at(p, q, r, s) - at(q, p, s, r);
                        largest = largest.max(d.norm());
                    }
                }
            }
        }
        let size = v.iter().fold(0.0f64, |a, z| a.max(z.norm()));
        assert!(size > 0.1, "{size}");
        assert!(largest < 1e-13 * size, "{largest} of {size}");
    }
}
