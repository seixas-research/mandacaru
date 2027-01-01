//! DFT+U on the crystal: the correlated shell of an atom is the Loewdin-orthonormalized valence
//! radial function of its channel ([`mandacaru_basis::Basis::correlated_function`]), so the
//! occupation matrix of the shell is the block of
//! `S_k^(1/2) D_k S_k^(1/2)` of that function's `2l+1` components, summed over the k-points (the
//! overlap `S_k` of the Bloch sums; the orthonormalization of the whole lattice is the block
//! diagonal of those). The occupations are completed over the space group (the irreducible
//! k-points carry the weight of their stars) by rotating the real harmonics of the shell with the
//! Wigner matrix of each operation and permuting the atoms. The energy and the shell potentials
//! come from the same evaluator as the molecule (`MolecularHubbard::shell_response`: Dudarev,
//! Liechtenstein, the average-field double counting, restricted or unrestricted spin).
use super::{hermitian, Matrix, Solid, State};
use crate::{
    hubbard::{MolecularHubbard, MolecularHubbardShell},
    invalid,
    real::MolecularReal,
};
use mandacaru_basis::Basis;
use mandacaru_math::{linalg::eigen, Result};
use mandacaru_models::{elements::SYMBOLS, hubbard_request::Request};
use nalgebra::DMatrix;
use num_complex::Complex;

mod coupled;
mod response;
mod spinor;
mod transition;
pub use response::ShellGroup;

/// The `+U` shells of a crystal and the square roots of the overlap of every k-point.
pub(super) struct CrystalHubbard<R: MolecularReal> {
    model: MolecularHubbard,
    /// The functions of each shell, `m = -l..=l`.
    indices: Vec<Vec<usize>>,
    /// `S_k^(1/2)` of every k-point.
    root: Vec<Matrix<R>>,
    /// The eigenvectors of `S_k` and the square roots of its eigenvalues.
    vectors: Vec<Matrix<R>>,
    roots: Vec<Vec<R>>,
    /// Cached Wigner `D^l` rotation matrices per `(space_group_op_idx, l)`, built once.
    wigner_cache: std::sync::OnceLock<Vec<Vec<Option<DMatrix<R>>>>>,
}

/// The occupation matrices of one correlated shell (real harmonics, `(2l+1)^2` row-major, one per
/// spin channel) and the energy it carries.
#[derive(Clone, Debug)]
pub struct HubbardOccupation {
    pub atom: usize,
    pub symbol: String,
    pub l: usize,
    /// Hartree.
    pub u: f64,
    /// Hartree.
    pub j: f64,
    pub occupations: Vec<Vec<f64>>,
}

/// The shell occupations of every channel: `[channel][shell]`, real symmetric `(2l+1)` matrices.
pub(super) type Occupations<R> = Vec<Vec<DMatrix<R>>>;

impl<R: MolecularReal> Solid<R> {
    /// This solid carrying the `hubbard_u` request: every atom of a named element gets the shell
    /// of the entry's angular momentum. An element the request names that the cell lacks, or a
    /// channel its basis has no function of, raises (the request is never partly applied).
    pub fn with_hubbard(mut self, basis: &Basis, request: &Request) -> Result<Self> {
        if request.entries.is_empty() {
            return Err(invalid("hubbard_u names no element"));
        }
        let m = self.m();
        let mut shells = vec![];
        let mut indices = vec![];
        for (a, &z) in self.numbers.iter().enumerate() {
            let Some(symbol) = (z != 0 && self.charges[a] != 0.)
                .then(|| SYMBOLS.get(z as usize - 1))
                .flatten()
            else {
                continue;
            };
            let Some(entry) = request.entries.iter().find(|e| e.symbol == *symbol) else {
                continue;
            };
            let p = 2 * entry.l + 1;
            let mut q = DMatrix::<f64>::zeros(m, p);
            let mut index = vec![];
            for column in 0..p {
                let wanted = column as i32 - entry.l as i32;
                let found = basis
                    .correlated_function(a, entry.l, wanted)
                    .ok_or_else(|| {
                        invalid(format!(
                            "the basis has no l = {} function on the {symbol} atom {a}",
                            entry.l
                        ))
                    })?;
                q[(found, column)] = 1.;
                index.push(found);
            }
            shells.push(MolecularHubbardShell {
                atom: a,
                symbol: (*symbol).to_string(),
                l: entry.l,
                u: entry.u,
                j: entry.j,
                ratios: entry.ratios,
                weights: Vec::new(),
                sphere_fraction: None,
                q,
                q_ao: DMatrix::zeros(m, p),
                metric: None,
            });
            indices.push(index);
        }
        if let Some(entry) = request
            .entries
            .iter()
            .find(|e| !shells.iter().any(|s| s.symbol == e.symbol))
        {
            return Err(invalid(format!(
                "hubbard_u names {}, which is not in the cell",
                entry.symbol
            )));
        }
        let mut root = vec![];
        let mut vectors = vec![];
        let mut roots = vec![];
        for s in &self.overlap {
            let (values, v) = eigen(s.clone())?;
            if values.iter().any(|x| *x <= R::OVERLAP_FLOOR) {
                return Err(invalid("the overlap of the periodic basis is singular"));
            }
            let r: Vec<R> = values.iter().map(|x| x.root()).collect();
            let scaled = DMatrix::from_fn(m, m, |i, j| v[(i, j)] * Complex::new(r[j], R::ZERO));
            root.push(hermitian(&(scaled * v.adjoint())));
            vectors.push(v);
            roots.push(r);
        }
        self.hubbard = Some(CrystalHubbard {
            model: MolecularHubbard {
                form: request.form(),
                projector: request.projector(),
                shells,
            },
            indices,
            root,
            vectors,
            roots,
            wigner_cache: std::sync::OnceLock::new(),
        });
        Ok(self)
    }

    /// Whether the solid carries a `hubbard_u` request.
    pub fn has_hubbard(&self) -> bool {
        self.hubbard.is_some()
    }

    /// The occupation matrices of the shells of the bands `coefficients` filled as `occupations`
    /// say: `n^s = sum_k w_k Re[Q^T S^(1/2) D S^(1/2) Q]` per spin (a restricted channel holds both
    /// spins, so its matrix is halved), completed over the space group.
    pub(crate) fn hubbard_occupations(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        channels: usize,
        exact: f64,
    ) -> Occupations<R> {
        let Some(h) = self.hubbard.as_ref() else {
            return vec![];
        };
        let (m, nk) = (self.m(), self.kpoints.len());
        let mut n: Occupations<R> = (0..channels)
            .map(|_| {
                h.indices
                    .iter()
                    .map(|i| DMatrix::zeros(i.len(), i.len()))
                    .collect()
            })
            .collect();
        for b in 0..channels * nk {
            let (k, ch) = (b % nk, b / nk);
            let used: Vec<usize> = (0..m)
                .filter(|&i| occupations[b][i].mag() > R::constant(1e-14))
                .collect();
            if used.is_empty() {
                continue;
            }
            let c = DMatrix::from_fn(m, used.len(), |a, i| coefficients[b][(a, used[i])]);
            let wk = R::constant(self.kpoints[k].weight);
            for (s, index) in h.indices.iter().enumerate() {
                let p = index.len();
                let rows = DMatrix::from_fn(p, m, |i, j| h.root[k][(index[i], j)]);
                let g = rows * &c;
                for (i, &band) in used.iter().enumerate() {
                    let f = wk * occupations[b][band];
                    for a in 0..p {
                        for d in 0..p {
                            n[ch][s][(a, d)] += (g[(a, i)] * g[(d, i)].conj()).re * f;
                        }
                    }
                }
            }
        }
        self.hubbard_complete(n, channels, exact)
    }

    /// The occupation matrices of a Hermitian density matrix per block (atomic-orbital basis,
    /// channel-major, holding the spin degeneracy of a restricted channel): the same map as
    /// [`Self::hubbard_occupations`], linear in the density, so it is also the change of the
    /// occupations under a change of the density.
    pub(crate) fn hubbard_occupations_of(
        &self,
        density: &[Matrix<R>],
        channels: usize,
        exact: f64,
    ) -> Occupations<R> {
        let Some(h) = self.hubbard.as_ref() else {
            return vec![];
        };
        let (m, nk) = (self.m(), self.kpoints.len());
        let mut n: Occupations<R> = (0..channels)
            .map(|_| {
                h.indices
                    .iter()
                    .map(|i| DMatrix::zeros(i.len(), i.len()))
                    .collect()
            })
            .collect();
        for (b, d) in density.iter().enumerate().take(channels * nk) {
            let (k, ch) = (b % nk, b / nk);
            let wk = R::constant(self.kpoints[k].weight);
            for (s, index) in h.indices.iter().enumerate() {
                let p = index.len();
                let rows = DMatrix::from_fn(p, m, |i, j| h.root[k][(index[i], j)]);
                let block = &rows * d * rows.adjoint();
                for a in 0..p {
                    for e in 0..p {
                        n[ch][s][(a, e)] += block[(a, e)].re * wk;
                    }
                }
            }
        }
        self.hubbard_complete(n, channels, exact)
    }

    /// The raw occupations `n` (the k-sum over the solved points, both spins in a restricted
    /// channel) halved for a restricted channel and completed over the space group.
    fn hubbard_complete(
        &self,
        mut n: Occupations<R>,
        channels: usize,
        exact: f64,
    ) -> Occupations<R> {
        if channels == 1 {
            for shell in &mut n[0] {
                *shell *= R::constant(0.5);
            }
        }
        self.hubbard_symmetrize(n, channels, exact)
    }

    /// The occupation matrices `n` of the irreducible k-points completed over the space group.
    fn hubbard_symmetrize(
        &self,
        mut n: Occupations<R>,
        channels: usize,
        exact: f64,
    ) -> Occupations<R> {
        let Some(h) = self.hubbard.as_ref() else {
            return vec![];
        };
        if let Some(sym) = self.active_symmetry(exact) {
            let inverse = R::constant(1. / sym.len() as f64);
            let mut out: Occupations<R> = n
                .iter()
                .map(|c| {
                    c.iter()
                        .map(|x| DMatrix::zeros(x.nrows(), x.ncols()))
                        .collect()
                })
                .collect();
            let cached = h.wigner_cache.get_or_init(|| {
                let mut used_ls = [false; 8];
                for shell in &h.model.shells {
                    if shell.l < 8 {
                        used_ls[shell.l] = true;
                    }
                }
                sym.rotations
                    .iter()
                    .map(|op| {
                        (0..8)
                            .map(|l| {
                                used_ls[l].then(|| {
                                    let w = super::super::symmetry::wigner(op, l);
                                    let p = 2 * l + 1;
                                    DMatrix::from_fn(p, p, |i, j| R::constant(w[i][j]))
                                })
                            })
                            .collect()
                    })
                    .collect()
            });
            for (op_idx, (op, partner)) in sym.rotations.iter().zip(&sym.atom).enumerate() {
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
                    let owned_d;
                    let d = if let Some(Some(mat)) =
                        cached.get(op_idx).and_then(|row| row.get(shell.l))
                    {
                        mat
                    } else {
                        let w = super::super::symmetry::wigner(op, shell.l);
                        let p = 2 * shell.l + 1;
                        owned_d = DMatrix::from_fn(p, p, |i, j| R::constant(w[i][j]));
                        &owned_d
                    };
                    for c in 0..channels {
                        let rotated = d * &n[c][s] * d.transpose();
                        out[c][t] += rotated * inverse;
                    }
                }
            }
            n = out;
        }
        n
    }

    /// The energy `E_U` and the potentials `V^s = dE/dn^s` of the occupations (`[channel][shell]`).
    /// `shifts` (one per shell, or empty) is the uniform shift `alpha` of the linear response: it
    /// adds `alpha tr n` to the energy and `alpha` to the diagonal of the potential.
    pub(crate) fn hubbard_potentials(
        &self,
        n: &Occupations<R>,
        shifts: &[R],
    ) -> Result<(R, Occupations<R>)> {
        let Some(h) = self.hubbard.as_ref() else {
            return Ok((R::ZERO, vec![]));
        };
        let channels = n.len();
        let spins = R::constant(if channels == 1 { 2. } else { 1. });
        let mut total = R::ZERO;
        let mut v: Occupations<R> = vec![vec![]; channels];
        for (s, shell) in h.model.shells.iter().enumerate() {
            let per_spin: Vec<DMatrix<R>> = n.iter().map(|c| c[s].clone()).collect();
            let (energy, mut potentials) = h.model.shell_response(&self.ctx, shell, &per_spin)?;
            total += energy;
            if let Some(&alpha) = shifts.get(s) {
                for (c, p) in potentials.iter_mut().enumerate() {
                    for i in 0..p.nrows() {
                        p[(i, i)] += alpha;
                        total += alpha * n[c][s][(i, i)] * spins;
                    }
                }
            }
            for (c, p) in potentials.into_iter().enumerate() {
                v[c].push(p);
            }
        }
        Ok((total, v))
    }

    /// The Fock addition of k-point `k` and channel `ch`: `S^(1/2) Q V Q^T S^(1/2)`.
    pub(crate) fn hubbard_fock(&self, k: usize, v: &[DMatrix<R>]) -> Matrix<R> {
        let m = self.m();
        let mut out = Matrix::<R>::zeros(m, m);
        let Some(h) = self.hubbard.as_ref() else {
            return out;
        };
        for (index, v) in h.indices.iter().zip(v) {
            let p = index.len();
            let a = DMatrix::from_fn(m, p, |i, j| h.root[k][(i, index[j])]);
            let vc = v.map(|x| Complex::new(x, R::ZERO));
            out += &a * vc * a.adjoint();
        }
        out
    }

    /// What the imaginary (antisymmetric) part of the shell occupations of complex bands adds to
    /// the shell potentials: `V(n) - V(Re n)` per channel and shell, complex Hermitian in the real
    /// harmonics of the shell. The SCF forms the real occupations only (its bands are real at
    /// every time-reversed pair); a propagated density carries the current through the shell in
    /// `Im n`, and the Fock pass of a real-time step adds this difference to the real potentials
    /// it already applied. The occupations are the unsymmetrized k sum (a kicked density keeps no
    /// operation of the group).
    pub(super) fn hubbard_imaginary_potentials(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        channels: usize,
        exact: f64,
    ) -> Result<Vec<Vec<Matrix<R>>>> {
        let Some(h) = self.hubbard.as_ref() else {
            return Ok(vec![]);
        };
        let (m, nk) = (self.m(), self.kpoints.len());
        let mut n: Vec<Vec<Matrix<R>>> = (0..channels)
            .map(|_| {
                h.indices
                    .iter()
                    .map(|i| Matrix::<R>::zeros(i.len(), i.len()))
                    .collect()
            })
            .collect();
        for b in 0..channels * nk {
            let (k, ch) = (b % nk, b / nk);
            let used: Vec<usize> = (0..m)
                .filter(|&i| occupations[b][i].mag() > R::constant(1e-14))
                .collect();
            if used.is_empty() {
                continue;
            }
            let c = DMatrix::from_fn(m, used.len(), |a, i| coefficients[b][(a, used[i])]);
            let wk = R::constant(self.kpoints[k].weight);
            for (s, index) in h.indices.iter().enumerate() {
                let p = index.len();
                let rows = DMatrix::from_fn(p, m, |i, j| h.root[k][(index[i], j)]);
                let g = rows * &c;
                for (i, &band) in used.iter().enumerate() {
                    let f = Complex::new(wk * occupations[b][band], R::ZERO);
                    for a in 0..p {
                        for d in 0..p {
                            n[ch][s][(a, d)] += g[(a, i)] * g[(d, i)].conj() * f;
                        }
                    }
                }
            }
        }
        if channels == 1 {
            for shell in &mut n[0] {
                *shell *= Complex::new(R::constant(0.5), R::ZERO);
            }
        }
        // The k-points of a field's little group: complete both parts over the group.
        let part = |f: fn(&Complex<R>) -> R| -> Occupations<R> {
            n.iter()
                .map(|c| c.iter().map(|x| x.map(|z| f(&z))).collect())
                .collect()
        };
        let re = self.hubbard_symmetrize(part(|z| z.re), channels, exact);
        let im = self.hubbard_symmetrize(part(|z| z.im), channels, exact);
        let n: Vec<Vec<Matrix<R>>> = re
            .iter()
            .zip(&im)
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| a.zip_map(b, Complex::new))
                    .collect()
            })
            .collect();
        let mut out: Vec<Vec<Matrix<R>>> = vec![vec![]; channels];
        for (s, shell) in h.model.shells.iter().enumerate() {
            let full: Vec<Matrix<R>> = n.iter().map(|c| c[s].clone()).collect();
            let real: Vec<Matrix<R>> = full
                .iter()
                .map(|x| x.map(|z| Complex::new(z.re, R::ZERO)))
                .collect();
            let with = h.model.shell_potentials(&self.ctx, shell, &full)?;
            let without = h.model.shell_potentials(&self.ctx, shell, &real)?;
            for (ch, (a, b)) in with.iter().zip(&without).enumerate() {
                out[ch].push(a - b);
            }
        }
        Ok(out)
    }

    /// The Fock addition `S^(1/2) Q V Q^T S^(1/2)` of k-point `k` for complex Hermitian shell
    /// potentials `v`.
    pub(super) fn hubbard_fock_complex(&self, k: usize, v: &[Matrix<R>]) -> Matrix<R> {
        let m = self.m();
        let mut out = Matrix::<R>::zeros(m, m);
        let Some(h) = self.hubbard.as_ref() else {
            return out;
        };
        for (index, v) in h.indices.iter().zip(v) {
            let a = DMatrix::from_fn(m, index.len(), |i, j| h.root[k][(i, index[j])]);
            out += &a * v * a.adjoint();
        }
        out
    }

    /// The report of the shells at the occupations `n`.
    pub(super) fn hubbard_report(&self, n: &Occupations<R>) -> Vec<HubbardOccupation> {
        let Some(h) = self.hubbard.as_ref() else {
            return vec![];
        };
        h.model
            .shells
            .iter()
            .enumerate()
            .map(|(s, shell)| HubbardOccupation {
                atom: shell.atom,
                symbol: shell.symbol.clone(),
                l: shell.l,
                u: shell.u,
                j: shell.j,
                occupations: n
                    .iter()
                    .map(|c| c[s].iter().map(|x| x.report()).collect())
                    .collect(),
            })
            .collect()
    }

    /// The overlap response of the `+U` energy at fixed band coefficients: per block
    /// (channel-major, weighted by the k-point) the Hermitian `Z` with `dE_U = sum_b tr[Z_b dS_b]`
    /// along any motion of the atoms or the cell, `E_U` depending on the overlap through the
    /// Loewdin occupations only. With `L = S^(1/2) = U r U^T`, `D` the density matrix of the block,
    /// `V` the shell potential in the orthonormal basis, `M = D L V + V L D` and
    /// `Z = U [(U^T M U)_ab / (r_a + r_b)] U^T`: the eigenbasis derivative of the square root.
    /// `None` without a request.
    pub(crate) fn hubbard_response(&self, state: &State<R>) -> Result<Option<Vec<Matrix<R>>>> {
        if self.hubbard.is_none() {
            return Ok(None);
        }
        let (m, nk) = (self.m(), self.kpoints.len());
        let n = self.hubbard_occupations(
            &state.coefficients,
            &state.occupations,
            state.channels,
            state.exchange_fraction,
        );
        let (_, v) = self.hubbard_potentials(&n, &[])?;
        let mut out = Vec::with_capacity(state.channels * nk);
        for b in 0..state.channels * nk {
            let (k, ch) = (b % nk, b / nk);
            let used: Vec<usize> = (0..m)
                .filter(|&i| state.occupations[b][i].mag() > R::constant(1e-14))
                .collect();
            let c = DMatrix::from_fn(m, used.len(), |a, i| state.coefficients[b][(a, used[i])]);
            let scaled = DMatrix::from_fn(m, used.len(), |a, i| {
                c[(a, i)] * Complex::new(state.occupations[b][used[i]], R::ZERO)
            });
            let d = scaled * c.adjoint();
            let z = self.hubbard_overlap_response(k, &d, &v[ch]);
            let wk = Complex::new(R::constant(self.kpoints[k].weight), R::ZERO);
            out.push(z.map(|e| e * wk));
        }
        Ok(Some(out))
    }

    /// The derivative with respect to the overlap of `sum_shells tr[V n]` at k-point `k`, `n` the
    /// shell occupations of the density matrix `density`, at fixed `V` and `density`: the `Z` of
    /// [`Self::hubbard_response`] without the k weight. Zero without a request.
    pub(crate) fn hubbard_overlap_response(
        &self,
        k: usize,
        density: &Matrix<R>,
        v: &[DMatrix<R>],
    ) -> Matrix<R> {
        let m = self.m();
        let Some(h) = self.hubbard.as_ref() else {
            return Matrix::<R>::zeros(m, m);
        };
        let mut potential = Matrix::<R>::zeros(m, m);
        for (index, v) in h.indices.iter().zip(v) {
            for (i, &ri) in index.iter().enumerate() {
                for (j, &rj) in index.iter().enumerate() {
                    potential[(ri, rj)] += Complex::new(v[(i, j)], R::ZERO);
                }
            }
        }
        let x = density * &h.root[k] * potential;
        let sym = &x + x.adjoint();
        let rotated = h.vectors[k].adjoint() * sym * &h.vectors[k];
        let divided = DMatrix::from_fn(m, m, |a, b| {
            rotated[(a, b)] * Complex::new(R::ONE / (h.roots[k][a] + h.roots[k][b]), R::ZERO)
        });
        &h.vectors[k] * divided * h.vectors[k].adjoint()
    }
}
