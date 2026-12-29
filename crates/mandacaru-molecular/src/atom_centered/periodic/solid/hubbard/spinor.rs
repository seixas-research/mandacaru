//! DFT+U of a spinor crystal: the spin blocks `[uu, ud, du, dd]` of the shell occupation matrices,
//! completed over the operations of the group with the orbital Wigner matrix and the SU(2) matrix
//! of the rotation, the spinor evaluator of the model, the Fock addition and the overlap response.
use super::super::{Matrix, Options, Solid};
use super::response::{bare_response, constraint_blocks, Bands};
use super::CrystalHubbard;
use crate::{invalid, real::MolecularReal};
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;

/// The four spin blocks `[uu, ud, du, dd]` (`n^{ss'}_{ab} = <a s|rho|b s'>`, `p x p`) of each
/// shell of a spinor state.
pub(in crate::atom_centered::periodic) type SpinorOccupations<R> = Vec<[Matrix<R>; 4]>;

/// The SU(2) matrix of the proper part `det(S) S` of an operation (an inversion does not act on
/// the spin): `U sigma_i U^dagger = sum_j P_ji sigma_j`.
fn spin_rotation(s: &[[f64; 3]; 3]) -> [[Complex<f64>; 2]; 2] {
    let det = s[0][0] * (s[1][1] * s[2][2] - s[1][2] * s[2][1])
        - s[0][1] * (s[1][0] * s[2][2] - s[1][2] * s[2][0])
        + s[0][2] * (s[1][0] * s[2][1] - s[1][1] * s[2][0]);
    let p: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| det * s[i][j]));
    let cos = ((p[0][0] + p[1][1] + p[2][2] - 1.) / 2.).clamp(-1., 1.);
    let theta = cos.acos();
    let sin = theta.sin();
    let axis: [f64; 3] = if sin > 1e-9 {
        [
            (p[2][1] - p[1][2]) / (2. * sin),
            (p[0][2] - p[2][0]) / (2. * sin),
            (p[1][0] - p[0][1]) / (2. * sin),
        ]
    } else if cos < 0. {
        // A half turn: P = 2 n n^T - 1.
        let diagonal = [
            (p[0][0] + 1.) / 2.,
            (p[1][1] + 1.) / 2.,
            (p[2][2] + 1.) / 2.,
        ];
        let i = (0..3)
            .max_by(|&a, &b| diagonal[a].total_cmp(&diagonal[b]))
            .unwrap_or(0);
        let norm = diagonal[i].sqrt();
        std::array::from_fn(|j| {
            if j == i {
                norm
            } else {
                (p[i][j] + p[j][i]) / (4. * norm)
            }
        })
    } else {
        return [
            [Complex::new(1., 0.), Complex::new(0., 0.)],
            [Complex::new(0., 0.), Complex::new(1., 0.)],
        ];
    };
    let (c, s2) = ((theta / 2.).cos(), (theta / 2.).sin());
    [
        [
            Complex::new(c, -s2 * axis[2]),
            Complex::new(-s2 * axis[1], -s2 * axis[0]),
        ],
        [
            Complex::new(s2 * axis[1], -s2 * axis[0]),
            Complex::new(c, s2 * axis[2]),
        ],
    ]
}

/// `sigma_y n^* sigma_y`: the time-reversed image of the blocks (real orbitals).
fn reversed<R: MolecularReal>(b: &[Matrix<R>; 4]) -> [Matrix<R>; 4] {
    [
        b[3].map(|z| z.conj()),
        b[2].map(|z| -z.conj()),
        b[1].map(|z| -z.conj()),
        b[0].map(|z| z.conj()),
    ]
}

impl<R: MolecularReal> Solid<R> {
    fn crystal_hubbard(&self) -> Option<&CrystalHubbard<R>> {
        self.hubbard.as_ref()
    }

    /// The report of a spinor state's shells: the real diagonal blocks `uu` and `dd` of the
    /// occupation matrices (real harmonics, row-major), one entry per spin channel.
    pub(in super::super) fn hubbard_spinor_report(
        &self,
        n: &SpinorOccupations<R>,
    ) -> Vec<super::HubbardOccupation> {
        let Some(h) = self.crystal_hubbard() else {
            return vec![];
        };
        h.model
            .shells
            .iter()
            .zip(n)
            .map(|(shell, blocks)| super::HubbardOccupation {
                atom: shell.atom,
                symbol: shell.symbol.clone(),
                l: shell.l,
                u: shell.u,
                j: shell.j,
                occupations: [0, 3]
                    .iter()
                    .map(|&b| blocks[b].iter().map(|z| z.re.report()).collect())
                    .collect(),
            })
            .collect()
    }

    /// The spin blocks of the occupation matrices of a spinor state (`2m x bands` coefficients per
    /// k-point, one electron per band): `n^{ss'} = sum_k w_k Q^T S^(1/2) D^{ss'} S^(1/2) Q`,
    /// completed over the operations of the group (the orbital harmonics by the Wigner matrix,
    /// the spin by the SU(2) matrix of the rotation, an operation with time reversal by
    /// `sigma_y n^* sigma_y`) and, for a state without start moments (`magnetic` false), with a
    /// group or without, averaged with the time-reversed image (the merged k mesh lists only one
    /// of `k` and `-k`).
    pub(in crate::atom_centered::periodic) fn hubbard_spinor_occupations(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        exact: f64,
        magnetic: bool,
    ) -> SpinorOccupations<R> {
        let Some(h) = self.crystal_hubbard() else {
            return vec![];
        };
        let m = self.m();
        let zero = || Complex::new(R::ZERO, R::ZERO);
        let mut n: SpinorOccupations<R> = h
            .indices
            .iter()
            .map(|i| std::array::from_fn(|_| DMatrix::from_element(i.len(), i.len(), zero())))
            .collect();
        for (k, c) in coefficients.iter().enumerate() {
            let used: Vec<usize> = (0..c.ncols())
                .filter(|&i| occupations[k][i].mag() > R::constant(1e-14))
                .collect();
            if used.is_empty() {
                continue;
            }
            let up = DMatrix::from_fn(m, used.len(), |a, i| c[(a, used[i])]);
            let down = DMatrix::from_fn(m, used.len(), |a, i| c[(m + a, used[i])]);
            let wk = R::constant(self.kpoints[k].weight);
            for (s, index) in h.indices.iter().enumerate() {
                let p = index.len();
                let rows = DMatrix::from_fn(p, m, |i, j| h.root[k][(index[i], j)]);
                let g = [&rows * &up, &rows * &down];
                for (i, &band) in used.iter().enumerate() {
                    let f = Complex::new(wk * occupations[k][band], R::ZERO);
                    for (block, nb) in n[s].iter_mut().enumerate() {
                        let (a, b) = (block / 2, block % 2);
                        for x in 0..p {
                            for y in 0..p {
                                nb[(x, y)] += g[a][(x, i)] * g[b][(y, i)].conj() * f;
                            }
                        }
                    }
                }
            }
        }
        let time_reversal = !magnetic;
        if let Some(sym) = self.active_symmetry(exact) {
            let inverse = Complex::new(R::constant(1. / sym.len() as f64), R::ZERO);
            let mut out: SpinorOccupations<R> = n
                .iter()
                .map(|b| {
                    std::array::from_fn(|i| {
                        DMatrix::from_element(b[i].nrows(), b[i].ncols(), zero())
                    })
                })
                .collect();
            for ((op, partner), anti) in sym.rotations.iter().zip(&sym.atom).zip(&sym.reversal) {
                let u = spin_rotation(op)
                    .map(|row| row.map(|z| Complex::new(R::constant(z.re), R::constant(z.im))));
                let mut wigners: Vec<Option<DMatrix<R>>> = vec![None; 8];
                for (s, shell) in h.model.shells.iter().enumerate() {
                    let target = partner[shell.atom] as usize;
                    let Some(t) = h
                        .model
                        .shells
                        .iter()
                        .position(|x| x.atom == target && x.l == shell.l)
                    else {
                        continue;
                    };
                    let d = wigners[shell.l].get_or_insert_with(|| {
                        let w = super::super::super::symmetry::wigner(op, shell.l);
                        let p = 2 * shell.l + 1;
                        DMatrix::from_fn(p, p, |i, j| R::constant(w[i][j]))
                    });
                    let dc = d.map(|x| Complex::new(x, R::ZERO));
                    let orbital: Vec<Matrix<R>> =
                        n[s].iter().map(|b| &dc * b * dc.transpose()).collect();
                    let p = shell.size();
                    let mut rotated: [Matrix<R>; 4] =
                        std::array::from_fn(|_| DMatrix::from_element(p, p, zero()));
                    for sp in 0..2 {
                        for tp in 0..2 {
                            for sa in 0..2 {
                                for ta in 0..2 {
                                    let factor = u[sp][sa] * u[tp][ta].conj();
                                    rotated[2 * sp + tp] += &orbital[2 * sa + ta] * factor;
                                }
                            }
                        }
                    }
                    let rotated = if *anti { reversed(&rotated) } else { rotated };
                    for (o, r) in out[t].iter_mut().zip(&rotated) {
                        *o += r * inverse;
                    }
                }
            }
            n = out;
        }
        if time_reversal {
            let half = Complex::new(R::constant(0.5), R::ZERO);
            for blocks in &mut n {
                let image = reversed(blocks);
                for (b, i) in blocks.iter_mut().zip(&image) {
                    *b = (&*b + i) * half;
                }
            }
        }
        n
    }

    /// The energy `E_U` and the spin blocks of the shell potentials `V^{ss'}` of the spinor
    /// occupations. `shifts` (one per shell, or empty) is the uniform shift `alpha` of the linear
    /// response: it adds `alpha tr n` (both spins) to the energy and `alpha` to the diagonal of
    /// the spin-diagonal blocks of the potential.
    pub(in crate::atom_centered::periodic) fn hubbard_spinor_potentials(
        &self,
        n: &SpinorOccupations<R>,
        shifts: &[R],
    ) -> Result<(R, SpinorOccupations<R>)> {
        let Some(h) = self.crystal_hubbard() else {
            return Ok((R::ZERO, vec![]));
        };
        let mut total = R::ZERO;
        let mut out = vec![];
        for (s, (shell, blocks)) in h.model.shells.iter().zip(n).enumerate() {
            let eval = h.model.spinor_shell_response(&self.ctx, shell, blocks)?;
            if !eval.energy.is_finite_value() {
                return Err(invalid("the spinor +U energy is not finite"));
            }
            total += eval.energy;
            let p = shell.size();
            let side = 2 * p;
            let v = eval.potential.as_slice();
            let mut potential: [Matrix<R>; 4] = std::array::from_fn(|k| {
                let (s, t) = (k / 2, k % 2);
                DMatrix::from_fn(p, p, |a, b| v[(s * p + a) * side + t * p + b])
            });
            if let Some(&alpha) = shifts.get(s) {
                for block in [0, 3] {
                    for i in 0..p {
                        potential[block][(i, i)] += Complex::new(alpha, R::ZERO);
                        total += alpha * blocks[block][(i, i)].re;
                    }
                }
            }
            out.push(potential);
        }
        Ok((total, out))
    }

    /// The embedding `sum_shells Q V^{ss'} Q^T` of the shell potentials in the `2m x 2m` orbital
    /// space, spin-major (the potential in the Loewdin basis).
    fn hubbard_spinor_embedding(&self, v: &SpinorOccupations<R>) -> Matrix<R> {
        let m = self.m();
        let mut out = Matrix::<R>::zeros(2 * m, 2 * m);
        let Some(h) = self.crystal_hubbard() else {
            return out;
        };
        for (index, blocks) in h.indices.iter().zip(v) {
            for (k, block) in blocks.iter().enumerate() {
                let (s, t) = (k / 2, k % 2);
                for (i, &ri) in index.iter().enumerate() {
                    for (j, &rj) in index.iter().enumerate() {
                        out[(s * m + ri, t * m + rj)] += block[(i, j)];
                    }
                }
            }
        }
        out
    }

    /// The Fock addition of k-point `k`: `(S^(1/2) x 1) Q V Q^T (S^(1/2) x 1)` (`2m x 2m`).
    pub(in crate::atom_centered::periodic) fn hubbard_spinor_fock(
        &self,
        k: usize,
        v: &SpinorOccupations<R>,
    ) -> Matrix<R> {
        let m = self.m();
        let Some(h) = self.crystal_hubbard() else {
            return Matrix::<R>::zeros(2 * m, 2 * m);
        };
        let e = self.hubbard_spinor_embedding(v);
        let mut out = Matrix::<R>::zeros(2 * m, 2 * m);
        for s in 0..2 {
            for t in 0..2 {
                let block = &h.root[k] * e.view((s * m, t * m), (m, m)).into_owned() * &h.root[k];
                out.view_mut((s * m, t * m), (m, m)).copy_from(&block);
            }
        }
        out
    }

    /// The overlap response of a spinor state's `+U` energy: the overlap acts on both spin
    /// components alike, so the `2m x 2m` response of the density `D` and the potential `V` reduces
    /// to the spin trace `Z_uu + Z_dd`, one `m x m` matrix per k-point (weighted by the k-point).
    pub(crate) fn hubbard_spinor_response(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        exact: f64,
        magnetic: bool,
    ) -> Result<Option<Vec<Matrix<R>>>> {
        if self.crystal_hubbard().is_none() {
            return Ok(None);
        }
        let m = self.m();
        let n = self.hubbard_spinor_occupations(coefficients, occupations, exact, magnetic);
        let (_, v) = self.hubbard_spinor_potentials(&n, &[])?;
        let potential = self.hubbard_spinor_embedding(&v);
        let mut out = Vec::with_capacity(coefficients.len());
        for (k, c) in coefficients.iter().enumerate() {
            let used: Vec<usize> = (0..c.ncols())
                .filter(|&i| occupations[k][i].mag() > R::constant(1e-14))
                .collect();
            let cu = DMatrix::from_fn(2 * m, used.len(), |a, i| c[(a, used[i])]);
            let scaled = DMatrix::from_fn(2 * m, used.len(), |a, i| {
                cu[(a, i)] * Complex::new(occupations[k][used[i]], R::ZERO)
            });
            let d = scaled * cu.adjoint();
            let z = self.overlap_response_of(k, &d, &potential);
            let wk = Complex::new(R::constant(self.kpoints[k].weight), R::ZERO);
            out.push(z.map(|e| e * wk));
        }
        Ok(Some(out))
    }

    /// The derivative with respect to the overlap of `tr[V n]` at k-point `k`, `n` the shell
    /// occupations of the `2m x 2m` density matrix `density`, at fixed `V` and `density`: the `Z`
    /// of [`Self::hubbard_spinor_response`] without the k weight.
    pub(in crate::atom_centered::periodic) fn hubbard_spinor_overlap_response(
        &self,
        k: usize,
        density: &Matrix<R>,
        v: &SpinorOccupations<R>,
    ) -> Matrix<R> {
        self.overlap_response_of(k, density, &self.hubbard_spinor_embedding(v))
    }

    fn overlap_response_of(&self, k: usize, d: &Matrix<R>, potential: &Matrix<R>) -> Matrix<R> {
        let m = self.m();
        let mut z = Matrix::<R>::zeros(m, m);
        let Some(h) = self.crystal_hubbard() else {
            return z;
        };
        for s in 0..2 {
            // X_ss = sum_u D_su S^(1/2) V_us.
            let mut x = Matrix::<R>::zeros(m, m);
            for u in 0..2 {
                let d_su = d.view((s * m, u * m), (m, m)).into_owned();
                let v_us = potential.view((u * m, s * m), (m, m)).into_owned();
                x += d_su * &h.root[k] * v_us;
            }
            let sym = &x + x.adjoint();
            let rotated = h.vectors[k].adjoint() * sym * &h.vectors[k];
            let divided = DMatrix::from_fn(m, m, |a, b| {
                rotated[(a, b)] * Complex::new(R::ONE / (h.roots[k][a] + h.roots[k][b]), R::ZERO)
            });
            z += &h.vectors[k] * divided * h.vectors[k].adjoint();
        }
        z
    }

    /// The projector of the shells `shells` in the band basis of k-point `k` of a spinor state:
    /// `M = sum_s sum_spin (Q_s^T S^(1/2) C_spin)^dagger (Q_s^T S^(1/2) C_spin)`.
    pub(in super::super) fn hubbard_spinor_shell_matrix(
        &self,
        c: &Matrix<R>,
        k: usize,
        shells: &[usize],
    ) -> Matrix<R> {
        let m = self.m();
        let count = c.ncols();
        let mut matrix = Matrix::<R>::zeros(count, count);
        let Some(h) = self.crystal_hubbard() else {
            return matrix;
        };
        for &s in shells {
            let index = &h.indices[s];
            let rows = DMatrix::from_fn(index.len(), m, |i, j| h.root[k][(index[i], j)]);
            for spin in 0..2 {
                let part = DMatrix::from_fn(m, count, |a, i| c[(spin * m + a, i)]);
                let g = &rows * part;
                matrix += g.adjoint() * g;
            }
        }
        matrix
    }

    /// The bare linear response of the occupations of every group of shells to its uniform shift:
    /// the sum over spinor states at fixed potentials, one electron per band, with the shell
    /// projector acting on both spin components alike ([`bare_response`], with its Fermi-surface
    /// term for a smeared state). Accumulated in `R`.
    pub(crate) fn hubbard_spinor_bare_response(
        &self,
        (coefficients, occupations, eigenvalues): (&[Matrix<R>], &[Vec<R>], &[Vec<R>]),
        options: &Options,
    ) -> Result<Vec<R>> {
        let Some(h) = self.crystal_hubbard() else {
            return Ok(vec![]);
        };
        let m = self.m();
        let groups = self.hubbard_groups();
        let bands = Bands {
            weights: (0..coefficients.len())
                .map(|k| R::constant(self.kpoints[k].weight))
                .collect(),
            levels: eigenvalues,
            occupations,
            degeneracy: 1.,
            smearing: options.smearing,
            constraints: constraint_blocks(options, 1, coefficients.len()),
        };
        Ok(bare_response(&bands, groups.len(), &|k, gi| {
            let c = &coefficients[k];
            let count = c.ncols();
            let mut matrix = Matrix::<R>::zeros(count, count);
            for &s in &groups[gi].shells {
                let index = &h.indices[s];
                let rows = DMatrix::from_fn(index.len(), m, |i, j| h.root[k][(index[i], j)]);
                for spin in 0..2 {
                    let part = DMatrix::from_fn(m, count, |a, i| c[(spin * m + a, i)]);
                    let g = &rows * part;
                    matrix += g.adjoint() * g;
                }
            }
            matrix
        }))
    }
}
