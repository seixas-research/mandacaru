//! The localized density fit (RI-LVL) of the exact exchange on a k mesh, sampled without folding
//! the mesh into a supercell. The pair density of the Bloch sums of the basis at `k'` and `k`,
//! `rho_{mu nu} = conj(phi^{k'}_mu) phi^k_nu`, has the phase `q = k - k'` and is fitted by the
//! auxiliary functions of the atoms `A` (of `mu`) and `B` (of `nu`) only, summed over the lattice
//! with that phase (`chi^q_P`), in the Coulomb metric of that set:
//! `c^P_{mu nu} = (V^q_AB)^-1 T^P_{mu nu}` with `T^P_{mu nu} = (chi^q_P | K_q rho_{mu nu})`.
//! The exchange operator at `k` is `K_{ab} = -f sum_{k'} w_k' sum_P [c^P^dagger D_k' T^P]_{ab}`
//! with the density matrix `D_k'` of the occupied bands at `k'`.
//!
//! The energy is `E = Re sum conj(c) B T` with the Hermitian weight `B(X) = -f/2 w_k w_k' g
//! sum_{s s'} D_k'^{s s'} X D_k^{s' s}`, and `c = L^-1 T` is not stationary, so the derivative
//! carries the dual coefficients `d = L^-1 B T` (see [`super::ri_local`], whose real Gamma-point
//! derivation this is the complex, per-wave-vector form of): `dE = Re sum conj(e) dT - Re sum
//! conj(d) dV c` with `e = d + B c`. In the form of the Coulomb-metric terms of
//! [`super::ri_k_terms`], `R_P(g) = sum conj(e^P_{mu nu}) rho_{mu nu}(g)` and `Gamma_QP = d^Q
//! conj(c^P)` (its Hermitian part twice), and the motion of the basis functions at fixed
//! coefficients is the action `a^k_nu(g) = conj(sum_{P mu} e^P_{mu nu} Phi_P(g) phi^{k'}_mu(g))`
//! on the basis functions of the block at `k` (the bra slots are the same terms of the reversed
//! pairs).
use super::{
    bloch::Bloch,
    exchange::Terms,
    ri::METRIC_FLOOR,
    ri_k::{reduced, WaveTables},
    ri_k_terms::{wave_groups, KetSide},
    ri_local::SPIN_BLOCKS,
    ri_mesh::MeshPairs,
    solid::Solid,
};
use crate::atom_centered::ri::inverse_root_above;
use crate::real::MolecularReal;
use mandacaru_math::{gemm::real_product, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::Arc;

type Matrix<R> = DMatrix<Complex<R>>;
type Planes<R> = (DMatrix<R>, DMatrix<R>);

/// The grid points handled at once by the streamed sums.
const CHUNK: usize = 1024;

/// The auxiliary functions of the atom pair `(A, B)` and the inverse of their Hermitian metric at
/// one wave vector (real and imaginary parts).
pub(super) struct LocalBlockC<R> {
    pub idx: Vec<usize>,
    pub inverse: Planes<R>,
}

/// `a b` of complex matrices.
fn cmul<R: MolecularReal>(a: &Planes<R>, b: &Planes<R>) -> Planes<R> {
    (
        real_product(&a.0, &b.0) - real_product(&a.1, &b.1),
        real_product(&a.0, &b.1) + real_product(&a.1, &b.0),
    )
}

/// The local blocks of the atom pairs `a <= b` (index `a * atoms + b`) of the Hermitian metric
/// `A + iB` of the auxiliary functions of one wave vector.
pub(super) fn local_blocks_complex<R: MolecularReal>(
    a: &DMatrix<R>,
    b: &DMatrix<R>,
    atom: &[usize],
    atoms: usize,
) -> Result<Vec<Option<LocalBlockC<R>>>> {
    // The k-mesh form of the localized fit has no error-free correction of its float32 solve
    // ([`super::ri_local`]), so it exists in float64 only.
    if std::mem::size_of::<R>() == 4 {
        return Err(crate::invalid(
            "precision=\"float32\" is not available for the local density fit (ri-lvl) on a k \
             mesh; use precision=\"float64\" or the ri-v fit",
        ));
    }
    let by_atom: Vec<Vec<usize>> = (0..atoms)
        .map(|at| (0..atom.len()).filter(|&p| atom[p] == at).collect())
        .collect();
    let mut blocks = Vec::with_capacity(atoms * atoms);
    for first in 0..atoms {
        for second in 0..atoms {
            if second < first {
                blocks.push(None);
                continue;
            }
            let mut idx = by_atom[first].clone();
            if second != first {
                idx.extend(&by_atom[second]);
            }
            if idx.is_empty() {
                blocks.push(None);
                continue;
            }
            let s = idx.len();
            // The real symmetric matrix `[[A, -B], [B, A]]` has the spectrum of `A + iB` twice,
            // and its inverse is the embedding of the complex one.
            let embedded = DMatrix::from_fn(2 * s, 2 * s, |i, j| {
                let (p, q) = (idx[i % s], idx[j % s]);
                match (i < s, j < s) {
                    (true, true) | (false, false) => a[(p, q)],
                    (true, false) => -b[(p, q)],
                    (false, true) => b[(p, q)],
                }
            });
            let root = inverse_root_above(embedded, R::constant(METRIC_FLOOR))?;
            let m = real_product(&root, &root.transpose());
            let inverse = (
                m.view((0, 0), (s, s)).into_owned(),
                m.view((s, 0), (s, s)).into_owned(),
            );
            blocks.push(Some(LocalBlockC { idx, inverse }));
        }
    }
    Ok(blocks)
}

/// The sums a wave vector's pairs contribute to the terms: `R_P(g)` and `Gamma_QP`.
struct Sums<R> {
    r: Planes<R>,
    gamma: Planes<R>,
}

impl<R: MolecularReal> Solid<R> {
    /// The density matrices (spin blocks) of a block's occupied bands: one for a collinear block,
    /// the four `m x m` blocks of a spinor's `2m x 2m` matrix; and the whole matrix.
    pub(super) fn density_blocks(
        &self,
        c: &Matrix<R>,
        occupation: &[R],
        degeneracy: R,
    ) -> (Vec<Matrix<R>>, Matrix<R>) {
        let m = self.m();
        let used = self.used_bands(occupation);
        let d = Self::local_density(c, occupation, &used, degeneracy);
        let blocks = if c.nrows() == m {
            vec![d.clone()]
        } else {
            SPIN_BLOCKS
                .iter()
                .map(|&(s, sp)| d.view((s * m, sp * m), (m, m)).into_owned())
                .collect()
        };
        (blocks, d)
    }

    /// The tables of the Gamma wave vector in the form of a wave's (the imaginary parts zero).
    fn gamma_wave_tables(&self, omega: f64) -> Result<WaveTables<R>> {
        let t = self.fit_tables(omega)?;
        let (naux, n) = (t.phi.nrows(), self.grid.len());
        let local = t
            .local
            .iter()
            .map(|block| {
                block.as_ref().map(|b| LocalBlockC {
                    idx: b.idx.clone(),
                    inverse: (b.inverse.clone(), DMatrix::zeros(b.idx.len(), b.idx.len())),
                })
            })
            .collect();
        let empty = || DMatrix::<R>::zeros(0, 0);
        Ok(WaveTables {
            phi_w: (t.phi_w.clone(), DMatrix::zeros(naux, n)),
            root: (empty(), empty()),
            metric: (empty(), empty()),
            local,
        })
    }

    /// The localized tables of the wave vector `q` (reduced to the first zone).
    fn local_wave_tables(&self, omega: f64, q: [f64; 3]) -> Result<Arc<WaveTables<R>>> {
        if reduced(q).1 {
            Ok(Arc::new(self.gamma_wave_tables(omega)?))
        } else {
            self.fit_wave_tables(omega, q)
        }
    }

    /// The basis functions of every atom.
    fn atom_functions(&self) -> Vec<Vec<usize>> {
        let mut by_atom = vec![vec![]; self.grid.rules.len()];
        for (o, &a) in self.function_atom.iter().enumerate() {
            by_atom[a].push(o);
        }
        by_atom
    }

    /// The pair densities `rho_{l b}(g) = conj(phi^{k'}_l(g)) phi^k_b(g)` of the grid points
    /// `first..first + width` (`width x m^2`, column `l m + b`).
    fn pair_rho(
        &self,
        bra_basis: &Bloch<R>,
        ket_basis: &Bloch<R>,
        first: usize,
        width: usize,
    ) -> Planes<R> {
        let m = self.m();
        let (bra, ket) = (&bra_basis.value, &ket_basis.value);
        let mut re = DMatrix::<R>::zeros(width, m * m);
        let mut im = DMatrix::<R>::zeros(width, m * m);
        for l in 0..m {
            for b in 0..m {
                let col = l * m + b;
                for g in 0..width {
                    let gg = first + g;
                    let (ar, ai) = (
                        bra.re[(l, gg)],
                        bra.im.as_ref().map_or(R::ZERO, |x| x[(l, gg)]),
                    );
                    let (br, bi) = (
                        ket.re[(b, gg)],
                        ket.im.as_ref().map_or(R::ZERO, |x| x[(b, gg)]),
                    );
                    re[(g, col)] = ar * br + ai * bi;
                    im[(g, col)] = ar * bi - ai * br;
                }
            }
        }
        (re, im)
    }

    /// `T^P_{l b} = (Phi_P | rho_{l b})` (`naux x m^2`).
    fn local_t(
        &self,
        tables: &WaveTables<R>,
        bra_basis: &Bloch<R>,
        ket_basis: &Bloch<R>,
    ) -> Planes<R> {
        let (naux, n, m) = (tables.phi_w.0.nrows(), self.grid.len(), self.m());
        let mut t = (
            DMatrix::<R>::zeros(naux, m * m),
            DMatrix::<R>::zeros(naux, m * m),
        );
        for first in (0..n).step_by(CHUNK) {
            let width = CHUNK.min(n - first);
            let (rr, ri) = self.pair_rho(bra_basis, ket_basis, first, width);
            let pr = tables.phi_w.0.columns(first, width).into_owned();
            let pi = tables.phi_w.1.columns(first, width).into_owned();
            t.0 += real_product(&pr, &rr) + real_product(&pi, &ri);
            t.1 += real_product(&pr, &ri) - real_product(&pi, &rr);
        }
        t
    }

    /// The local solve of `x` (`naux x m^2`, column `l m + b`): for every pair of functions on the
    /// atoms `A` (of `l`) and `B` (of `b`) the vector over the auxiliary functions of `A` and `B`
    /// is multiplied by the inverse metric of that set; entries outside the set are zero.
    fn local_solve_c(&self, blocks: &[Option<LocalBlockC<R>>], x: &Planes<R>) -> Planes<R> {
        let (m, atoms) = (self.m(), self.grid.rules.len());
        let by_atom = self.atom_functions();
        let mut out = (
            DMatrix::<R>::zeros(x.0.nrows(), m * m),
            DMatrix::<R>::zeros(x.0.nrows(), m * m),
        );
        for a in 0..atoms {
            for b in 0..atoms {
                let Some(block) = &blocks[a.min(b) * atoms + a.max(b)] else {
                    continue;
                };
                let cols: Vec<usize> = by_atom[a]
                    .iter()
                    .flat_map(|&l| by_atom[b].iter().map(move |&nu| l * m + nu))
                    .collect();
                if cols.is_empty() {
                    continue;
                }
                let gather = |plane: &DMatrix<R>| {
                    DMatrix::from_fn(block.idx.len(), cols.len(), |i, c| {
                        plane[(block.idx[i], cols[c])]
                    })
                };
                let solved = cmul(&block.inverse, &(gather(&x.0), gather(&x.1)));
                for (i, &p) in block.idx.iter().enumerate() {
                    for (c, &col) in cols.iter().enumerate() {
                        out.0[(p, col)] = solved.0[(i, c)];
                        out.1[(p, col)] = solved.1[(i, c)];
                    }
                }
            }
        }
        out
    }

    /// The matrices `X^P` (`m x m`) of the rows of `x`.
    fn rows_as_matrices(&self, x: &Planes<R>) -> Vec<Matrix<R>> {
        let m = self.m();
        (0..x.0.nrows())
            .map(|p| {
                Matrix::<R>::from_fn(m, m, |l, b| {
                    Complex::new(x.0[(p, l * m + b)], x.1[(p, l * m + b)])
                })
            })
            .collect()
    }

    /// `B(x)^P = scale sum_{s s'} D'^{s s'} X^P D^{s' s}` of every row of `x`.
    fn apply_weight(
        &self,
        x: &Planes<R>,
        (bra, ket): (&[Matrix<R>], &[Matrix<R>]),
        scale: R,
    ) -> Planes<R> {
        let m = self.m();
        let mut out = (
            DMatrix::<R>::zeros(x.0.nrows(), m * m),
            DMatrix::<R>::zeros(x.0.nrows(), m * m),
        );
        for (p, xp) in self.rows_as_matrices(x).iter().enumerate() {
            let mut acc = Matrix::<R>::zeros(m, m);
            for (i, &(s, sp)) in SPIN_BLOCKS.iter().take(bra.len()).enumerate() {
                acc += &bra[i] * xp * &ket[2 * sp + s];
            }
            for l in 0..m {
                for b in 0..m {
                    out.0[(p, l * m + b)] = acc[(l, b)].re * scale;
                    out.1[(p, l * m + b)] = acc[(l, b)].im * scale;
                }
            }
        }
        out
    }

    /// The exchange matrices of every block (on the basis, Hermitian) and the exchange energy of
    /// the localized fit on the whole k mesh.
    pub(super) fn fit_local_exchange_mesh(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        degeneracy: f64,
    ) -> Result<(Vec<Matrix<R>>, R)> {
        let nk = self.kpoints.len();
        let m = self.m();
        let spinor = coefficients[0].nrows() != m;
        let size = if spinor { 2 * m } else { m };
        let frac = R::constant(fraction);
        let deg = R::constant(degeneracy);
        let vm = if omega > 0. { 0. } else { self.mesh_madelung() };
        let channels = coefficients.len() / nk;
        let dens: Vec<(Vec<Matrix<R>>, Matrix<R>)> = coefficients
            .iter()
            .zip(occupations)
            .map(|(c, o)| self.density_blocks(c, o, deg))
            .collect();
        // The density matrices of the ket points: the blocks' own, or those of the orbitals the
        // group carries from them to the whole mesh.
        let mesh = self.mesh_pairs()?;
        let nj = mesh.fraction.len();
        let carried: Option<Vec<Vec<Matrix<R>>>> = if mesh.reduced {
            Some(
                self.reduced_kets(&mesh, coefficients, occupations)?
                    .iter()
                    .map(|(c, occ)| self.density_blocks(c, occ, deg).0)
                    .collect(),
            )
        } else {
            None
        };
        let ket_density = |channel: usize, j: usize| match &carried {
            Some(c) => &c[channel * nj + j],
            None => &dens[channel * nk + j].0,
        };
        let mut ops = vec![Matrix::<R>::zeros(size, size); coefficients.len()];
        for (q, pairs) in wave_groups(self, &mesh, true) {
            let tables = self.local_wave_tables(omega, q)?;
            for channel in 0..channels {
                for &(k, j, weight) in &pairs {
                    let b = channel * nk + k;
                    let basis = self.ket_bloch(&mesh, j)?;
                    let t = self.local_t(&tables, &basis, &self.bloch_k(k));
                    let c = self.local_solve_c(&tables.local, &t);
                    let (cm, tm) = (self.rows_as_matrices(&c), self.rows_as_matrices(&t));
                    let wp = frac * R::constant(weight);
                    let density = ket_density(channel, j);
                    for (i, &(s, sp)) in SPIN_BLOCKS.iter().take(density.len()).enumerate() {
                        let mut acc = Matrix::<R>::zeros(m, m);
                        for (cp, tp) in cm.iter().zip(&tm) {
                            acc += cp.adjoint() * &density[i] * tp;
                        }
                        let mut view = ops[b].view_mut((s * m, sp * m), (m, m));
                        view += acc.map(|z| z * Complex::new(-wp, R::ZERO));
                    }
                }
            }
        }
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let mut matrices = vec![];
        let mut energy = R::ZERO;
        for (b, mut op) in ops.into_iter().enumerate() {
            let k = b % nk;
            // A reduced mesh sums one ket point of each orbit of the little group.
            op = self.mesh_average(&mesh, k, op)?;
            // The potential of an isolated hole of the supercell of the mesh: `v_M S D S`.
            let one = self.one_body(k).0;
            let s = if spinor {
                super::spinor_exchange::doubled(one)
            } else {
                one.clone()
            };
            op += (&s * &dens[b].1 * &s) * Complex::new(frac * R::constant(vm), R::ZERO);
            let hermitian = (&op + op.adjoint()).map(|z| z * half);
            let wk = R::constant(self.kpoints[k].weight);
            for i in self.used_bands(&occupations[b]) {
                let ci = coefficients[b].column(i);
                energy += wk
                    * R::constant(0.5)
                    * occupations[b][i]
                    * (ci.adjoint() * &hermitian * ci)[(0, 0)].re;
            }
            matrices.push(hermitian);
        }
        Ok((matrices, energy))
    }

    /// The terms of the localized fit on the k mesh itself (see [`Self::fit_terms_mesh_of`]; the
    /// density blocks of every block are those of [`Self::density_blocks`], those of the ket points
    /// `kets`).
    #[allow(clippy::type_complexity)]
    pub(super) fn fit_local_terms_mesh(
        &self,
        (values, occupations): (&[Vec<Planes<R>>], &[Vec<R>]),
        densities: &[Vec<Matrix<R>>],
        (mesh, kets): (&MeshPairs, &KetSide<R>),
        (fraction, omega, degeneracy): (f64, f64, f64),
        stress: bool,
    ) -> Result<Terms<R>> {
        let nk = self.kpoints.len();
        let (n, m, atoms) = (self.grid.len(), self.m(), self.grid.rules.len());
        let frac = R::constant(fraction);
        let deg = R::constant(degeneracy);
        let es = self.exchange_es(omega);
        let (vm, vir1) = if omega > 0. {
            (0., [[0.; 3]; 3])
        } else {
            self.mesh_hole()
        };
        let channels = values.len() / nk;
        let mut density = vec![R::ZERO; n];
        let mut virial = [[R::ZERO; 3]; 3];
        let mut action = vec![];
        // The potential of an isolated hole: a `v_M` per unit overlap of every occupied band.
        for (b, (bands, occ)) in values.iter().zip(occupations).enumerate() {
            let wk = R::constant(self.kpoints[b % nk].weight);
            let nu = occ.len();
            let mut ar: Vec<DMatrix<R>> = vec![DMatrix::<R>::zeros(n, nu); bands.len()];
            let mut ai = ar.clone();
            for (j, &occupation) in occ.iter().enumerate() {
                let nj = occupation / deg;
                let weight = frac * R::constant(vm) * nj;
                for g in 0..n {
                    let mut norm = R::ZERO;
                    for (s, (pr, pi)) in bands.iter().enumerate() {
                        ar[s][(g, j)] += weight * pr[(g, j)];
                        ai[s][(g, j)] += weight * pi[(g, j)];
                        norm += pr[(g, j)] * pr[(g, j)] + pi[(g, j)] * pi[(g, j)];
                    }
                    density[g] += occupation * weight * norm * wk;
                }
                if stress {
                    for p in 0..3 {
                        for q in 0..3 {
                            virial[p][q] += frac * occupation * nj * R::constant(vir1[p][q]) * wk;
                        }
                    }
                }
            }
            action.extend(ar.into_iter().zip(ai));
        }
        let mut ao_re = vec![DMatrix::<R>::zeros(n, m); values.len()];
        let mut ao_im = ao_re.clone();
        let mut rest = Terms {
            action: vec![],
            density: vec![R::ZERO; n],
            field: vec![vec![[R::ZERO; 3]; n]; atoms],
            virial: [[R::ZERO; 3]; 3],
            direct: vec![[R::ZERO; 3]; atoms],
            direct_virial: [[R::ZERO; 3]; 3],
            ao: None,
            ao_im: None,
        };
        let mut at_gamma: Option<Sums<R>> = None;
        let nj = mesh.fraction.len();
        for (q, pairs) in wave_groups(self, mesh, true) {
            let gamma_group = reduced(q).1;
            let tables = self.local_wave_tables(omega, q)?;
            let phi = self.unweighted(&tables.phi_w);
            let naux = phi.0.nrows();
            let mut sums = Sums {
                r: (DMatrix::<R>::zeros(naux, n), DMatrix::<R>::zeros(naux, n)),
                gamma: (
                    DMatrix::<R>::zeros(naux, naux),
                    DMatrix::<R>::zeros(naux, naux),
                ),
            };
            for channel in 0..channels {
                for &(k, j, weight) in &pairs {
                    let basis = self.ket_bloch(mesh, j)?;
                    self.local_pair_terms(
                        (&tables, &phi),
                        (channel * nk + k, k),
                        (&basis, weight),
                        (
                            &kets.densities[channel * nj + j],
                            &densities[channel * nk + k],
                        ),
                        -R::constant(0.5) * frac * deg,
                        &mut sums,
                        (&mut ao_re, &mut ao_im),
                    );
                }
            }
            if gamma_group {
                at_gamma = Some(sums);
            } else {
                self.wave_motion(
                    (es, q),
                    (&tables.phi_w.0, &tables.phi_w.1),
                    (sums.r, sums.gamma),
                    stress,
                    &mut rest,
                )?;
            }
        }
        let tables = self.fit_tables(omega)?;
        let sums = at_gamma.ok_or_else(|| {
            crate::invalid("the localized fit of a k mesh has no pair at the Gamma wave vector")
        })?;
        let mut terms = self.fit_finish(
            &tables,
            es,
            (sums.r.0, sums.gamma.0),
            (action, Some(ao_re)),
            (density, virial),
            None,
            stress,
        )?;
        terms.ao_im = Some(ao_im);
        for a in 0..atoms {
            for g in 0..n {
                for k in 0..3 {
                    terms.field[a][g][k] += rest.field[a][g][k];
                }
            }
            for k in 0..3 {
                terms.direct[a][k] += rest.direct[a][k];
            }
        }
        for g in 0..n {
            terms.density[g] += rest.density[g];
        }
        for i in 0..3 {
            for j in 0..3 {
                terms.virial[i][j] += rest.virial[i][j];
                terms.direct_virial[i][j] += rest.direct_virial[i][j];
            }
        }
        Ok(terms)
    }

    /// The sums of one pair of k-points (`k` the block's, the ket point's basis `bra_basis` of
    /// weight `weight`): the fit coefficients, the dual ones, `R_P`, `Gamma` and the action on the
    /// basis functions of `k`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn local_pair_terms(
        &self,
        (tables, phi): (&WaveTables<R>, &Planes<R>),
        (b, k): (usize, usize),
        (bra_basis, weight): (&Bloch<R>, f64),
        (bra, ket): (&[Matrix<R>], &[Matrix<R>]),
        scale: R,
        sums: &mut Sums<R>,
        (ao_re, ao_im): (&mut [DMatrix<R>], &mut [DMatrix<R>]),
    ) {
        let (n, m) = (self.grid.len(), self.m());
        let naux = phi.0.nrows();
        let (wk, wkp) = (R::constant(self.kpoints[k].weight), R::constant(weight));
        let scale = scale * wk * wkp;
        let ket_basis = self.bloch_k(k);
        let t = self.local_t(tables, bra_basis, &ket_basis);
        let c = self.local_solve_c(&tables.local, &t);
        let u = self.apply_weight(&t, (bra, ket), scale);
        let d = self.local_solve_c(&tables.local, &u);
        let bc = self.apply_weight(&c, (bra, ket), scale);
        let e = (&d.0 + &bc.0, &d.1 + &bc.1);
        // `Gamma_PQ = conj(d^P) c^Q + conj(c^P) d^Q`, the weight of `-1/2 dV_PQ` (the convention
        // of the Coulomb-metric fit, `conj(c^P) c^Q`).
        let g_re = real_product(&d.0, &c.0.transpose()) + real_product(&d.1, &c.1.transpose());
        let g_im = real_product(&d.0, &c.1.transpose()) - real_product(&d.1, &c.0.transpose());
        sums.gamma.0 += &g_re + g_re.transpose();
        sums.gamma.1 += &g_im - g_im.transpose();
        // `e` as rows `(P, nu)` against the bra function `l`.
        let ee: Planes<R> = (
            DMatrix::from_fn(naux * m, m, |row, l| e.0[(row / m, l * m + row % m)]),
            DMatrix::from_fn(naux * m, m, |row, l| e.1[(row / m, l * m + row % m)]),
        );
        let bra_values = &bra_basis.value;
        for first in (0..n).step_by(CHUNK) {
            let width = CHUNK.min(n - first);
            let (rr, ri) = self.pair_rho(bra_basis, &ket_basis, first, width);
            let add_re = real_product(&e.0, &rr.transpose()) + real_product(&e.1, &ri.transpose());
            let add_im = real_product(&e.0, &ri.transpose()) - real_product(&e.1, &rr.transpose());
            let mut view = sums.r.0.columns_mut(first, width);
            view += add_re;
            let mut view = sums.r.1.columns_mut(first, width);
            view += add_im;
            let pre = bra_values.re.columns(first, width).into_owned();
            let pim = bra_values.im.as_ref().map_or_else(
                || DMatrix::zeros(m, width),
                |x| x.columns(first, width).into_owned(),
            );
            let z = cmul(&ee, &(pre, pim));
            for nu in 0..m {
                for g in 0..width {
                    let (mut xr, mut xi) = (R::ZERO, R::ZERO);
                    for p in 0..naux {
                        let (zr, zi) = (z.0[(p * m + nu, g)], z.1[(p * m + nu, g)]);
                        let (fr, fi) = (phi.0[(p, first + g)], phi.1[(p, first + g)]);
                        xr += fr * zr - fi * zi;
                        xi += fr * zi + fi * zr;
                    }
                    // The sweep adds this action as it is, so it carries the weights of both
                    // k-points (those of `e`).
                    ao_re[b][(first + g, nu)] += xr;
                    ao_im[b][(first + g, nu)] -= xi;
                }
            }
        }
    }
}
