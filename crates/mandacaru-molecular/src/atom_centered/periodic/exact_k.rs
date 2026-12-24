//! The exact exchange of a hybrid functional on a k mesh, without folding the mesh into its
//! supercell. The pair density of a Bloch function at `k'` and a function at `k`,
//! `conj(psi_k') phi_k`, has the Bloch phase `q = k - k'`, so its potential is the Hartree map of
//! that wave vector ([`super::ewald::Wave`]); the exchange operator of the bands at `k` is
//! `-f sum_k' w_k' sum_j n_j (rho_ja | V[rho_jb])` over every occupied band `j` of every mesh
//! point `k'`. The pair densities at `q = 0` are periodic and take the Gamma map. Only the Gamma
//! kernel has a `G = 0` term; the isolated-hole constant is that of the Born-von Karman
//! supercell of the mesh, so the sum is the one the folded supercell makes, over the pairs of
//! the cell instead of the pairs of the supercell.
use super::{
    ewald::{Electrostatics, Wave},
    ri_k::reduced,
    solid::Solid,
};
use crate::{atom_centered::engine::column_scaled, real::MolecularReal};
use mandacaru_math::{gemm::real_product, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::{Arc, Mutex};

type Matrix<R> = DMatrix<Complex<R>>;

/// The Hartree-map data per kernel (the range bits) and reduced wave vector (in billionths).
pub(super) type Waves<R> = Mutex<Vec<((u64, [i64; 3]), Arc<Wave<R>>)>>;

impl<R: MolecularReal> Solid<R> {
    /// Whether the exact exchange takes the k mesh of this solid itself: no density fit, and every
    /// point of the mesh kept (no time-reversal merging, no star reduction).
    pub(super) fn exact_on_mesh(&self) -> bool {
        let n = self.mesh_of();
        self.fit.is_none() && self.kpoints.len() > 1 && self.kpoints.len() == n[0] * n[1] * n[2]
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
        let wave = Arc::new(self.exchange_es(omega).wave(&self.grid, fraction));
        let mut held = self.waves.lock().unwrap_or_else(|e| e.into_inner());
        held.push((key, wave.clone()));
        wave
    }

    /// The exchange operator of the bands `bra` (`bands x points`, the bands of one k-point) from
    /// the occupied bands `ket` of another (`points x bands`), added to `op` in the band basis of
    /// `bra`; `wave` is the map of `q = k - k'` (`None` at Gamma).
    fn exact_exchange_pair(
        &self,
        (es, wave): (&Electrostatics<R>, Option<&Wave<R>>),
        (bra_re, bra_im): (&DMatrix<R>, &DMatrix<R>),
        (ket_re, ket_im): (&DMatrix<R>, &DMatrix<R>),
        weights: &[R],
        op: &mut Matrix<R>,
    ) -> Result<()> {
        let (m, n) = (bra_re.nrows(), bra_re.ncols());
        for (j, &weight) in weights.iter().enumerate() {
            // rho_ja = conj(psi_j) phi_a at the points (`bands x points`).
            let mut re = DMatrix::<R>::zeros(m, n);
            let mut im = DMatrix::<R>::zeros(m, n);
            for g in 0..n {
                let (xr, xi) = (ket_re[(g, j)], ket_im[(g, j)]);
                for a in 0..m {
                    re[(a, g)] = xr * bra_re[(a, g)] + xi * bra_im[(a, g)];
                    im[(a, g)] = xr * bra_im[(a, g)] - xi * bra_re[(a, g)];
                }
            }
            let (vre, vim) = match wave {
                Some(wave) => es.mean_wave(&self.grid, wave, (&re, &im))?,
                None => {
                    let small = R::constant(1e-9);
                    let vre = es.mean_potential_many(&self.grid, &re)?;
                    let vim = if im.iter().any(|v| v.mag() > small) {
                        es.mean_potential_many(&self.grid, &im)?
                    } else {
                        DMatrix::zeros(m, n)
                    };
                    (vre, vim)
                }
            };
            // `sum_g w_g conj(rho_a) V_b`.
            let (wre, wim) = (
                column_scaled(&re, &self.weight),
                column_scaled(&im, &self.weight),
            );
            let (vre_t, vim_t) = (vre.transpose(), vim.transpose());
            let gre = real_product(&wre, &vre_t) + real_product(&wim, &vim_t);
            let gim = real_product(&wre, &vim_t) - real_product(&wim, &vre_t);
            for a in 0..m {
                for b in 0..m {
                    op[(a, b)] += Complex::new(-weight * gre[(a, b)], -weight * gim[(a, b)]);
                }
            }
        }
        Ok(())
    }

    /// The exchange matrices of every block (on the basis) and the exchange energy of the exact
    /// exchange on the whole k mesh.
    pub(super) fn exact_exchange_mesh(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        degeneracy: f64,
    ) -> Result<(Vec<Matrix<R>>, R)> {
        let nk = self.kpoints.len();
        let m = self.m();
        let channels = coefficients.len() / nk;
        // A screened kernel is integrable: no neutralizing background, no isolated-hole term.
        let vm = if omega > 0. { 0. } else { self.mesh_madelung() };
        let frac = R::constant(fraction);
        let deg = R::constant(degeneracy);
        let es = self.exchange_es(omega);
        let mut matrices: Vec<Matrix<R>> = vec![];
        let mut energy = R::ZERO;
        for channel in 0..channels {
            let block = |k: usize| channel * nk + k;
            // Every band of every k-point at the grid points (`bands x points`), and the
            // occupied ones (`points x bands`).
            let all: Vec<(DMatrix<R>, DMatrix<R>)> = (0..nk)
                .map(|k| self.bloch[k].value.bands(&coefficients[block(k)]))
                .collect();
            let used: Vec<Vec<usize>> = (0..nk)
                .map(|k| Self::used_bands(&occupations[block(k)]))
                .collect();
            let occupied: Vec<(DMatrix<R>, DMatrix<R>)> = (0..nk)
                .map(|k| {
                    (
                        all[k].0.select_columns(&used[k]),
                        all[k].1.select_columns(&used[k]),
                    )
                })
                .collect();
            let bra: Vec<(DMatrix<R>, DMatrix<R>)> = all
                .iter()
                .map(|(r, i)| (r.transpose(), i.transpose()))
                .collect();
            // Time reversal pairs `k` with `-k` (the orbitals and the basis are real functions, so
            // `P(-k) = conj P(k)` and the exchange operator on the basis follows): the first of
            // each pair is computed, the second is its complex conjugate.
            let partner: Vec<usize> = (0..nk)
                .map(|k| {
                    let minus: [f64; 3] = self.kpoints[k].fraction.map(|f| -f);
                    (0..nk)
                        .find(|&p| {
                            let d: [f64; 3] =
                                std::array::from_fn(|i| minus[i] - self.kpoints[p].fraction[i]);
                            reduced(d).1
                        })
                        .unwrap_or(k)
                })
                .collect();
            let first = matrices.len();
            let mut energies = vec![R::ZERO; nk];
            for k in 0..nk {
                if partner[k] < k {
                    matrices.push(matrices[first + partner[k]].map(|z| z.conj()));
                    energy += energies[partner[k]];
                    energies[k] = energies[partner[k]];
                    continue;
                }
                let b = block(k);
                let mut op = Matrix::<R>::zeros(m, m);
                for kp in 0..nk {
                    let q: [f64; 3] = std::array::from_fn(|i| {
                        self.kpoints[k].fraction[i] - self.kpoints[kp].fraction[i]
                    });
                    let weights: Vec<R> = used[kp]
                        .iter()
                        .map(|&j| {
                            frac * R::constant(self.kpoints[kp].weight) * occupations[block(kp)][j]
                                / deg
                        })
                        .collect();
                    let (qr, at_gamma) = reduced(q);
                    let wave = (!at_gamma).then(|| self.exchange_wave(omega, qr));
                    self.exact_exchange_pair(
                        (es, wave.as_deref()),
                        (&bra[k].0, &bra[k].1),
                        (&occupied[kp].0, &occupied[kp].1),
                        &weights,
                        &mut op,
                    )?;
                }
                // The potential of an isolated hole of the supercell: a constant per unit
                // overlap of the occupied band.
                for &a in &used[k] {
                    op[(a, a)] +=
                        Complex::new(frac * R::constant(vm) * occupations[b][a] / deg, R::ZERO);
                }
                let hermitian =
                    (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
                let wk = R::constant(self.kpoints[k].weight);
                for &i in &used[k] {
                    energies[k] += wk * R::constant(0.5) * occupations[b][i] * hermitian[(i, i)].re;
                }
                energy += energies[k];
                let c = &coefficients[b];
                let s = self.one_body(k).0;
                matrices.push(s * c * &hermitian * c.adjoint() * s);
            }
        }
        Ok((matrices, energy))
    }
}
