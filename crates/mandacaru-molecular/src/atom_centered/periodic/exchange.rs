//! Exact exchange of a crystal solved at one k-point (the Gamma-centered mesh of one point). The
//! pair densities `conj(psi_j) psi_i` of Bloch functions of one k-point are periodic, so each is
//! the density of the lattice multipole/Ewald Hartree map; the exchange energy
//! `-f sum_ij f_i n_j E_H[conj(psi_j) psi_i]` (`n = f / degeneracy` the occupation per spin) is
//! the sum of their Hartree energies. The Hartree map drops the average of the potential, so a
//! unit pair density `i = j` sees a neutralizing background; the one-charge Madelung term of the
//! lattice restores the potential of an isolated hole: `E += f/2 v_M sum_i f_i n_i`.
use super::{
    ewald::Electrostatics,
    exchange_span::Shared,
    grid::{PeriodicGrid, Symmetric},
};
use super::{
    ewald::{ALPHA, NUCLEAR_REACH},
    lattice::Cell,
    solid::{Solid, State},
    truncation::FiniteCell,
};
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::f64::consts::PI;

type Matrix<R> = DMatrix<Complex<R>>;

/// The potential of a unit charge at the origin in its neutralizing lattice, `v_M` (Hartree, the
/// Madelung constant over the cell: `-2.8373 / L` for a cube of edge `L`), and the strain
/// derivative `d (v_M / 2) / d eps` of the half of it that is the energy of that charge.
pub(super) fn madelung(cell: &Cell, gvectors: &[([i32; 3], [f64; 3])]) -> (f64, [[f64; 3]; 3]) {
    let sa = ALPHA.sqrt();
    let volume = cell.volume;
    let (mut energy, mut vir) = (0., [[0.; 3]; 3]);
    for t in cell.translations_around([0.; 3], NUCLEAR_REACH) {
        let r = t.vector;
        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        if d < 1e-9 || d >= NUCLEAR_REACH {
            continue;
        }
        energy += 0.5 * libm::erfc(sa * d) / d;
        let f =
            libm::erfc(sa * d) / (d * d) + 2. * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d;
        for i in 0..3 {
            for k in 0..3 {
                vir[i][k] -= 0.5 * f * r[i] * r[k] / d;
            }
        }
    }
    for (_, g) in gvectors {
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let e =
            4. * PI / volume * (-g2 / (4. * ALPHA)).exp() / g2 * cell.kernel_factor(*g, g2, None);
        energy += e;
        let truncated = cell
            .is_isolated()
            .then(|| cell.truncated_slope(*g, None, ALPHA));
        for i in 0..3 {
            for k in 0..3 {
                let delta = if i == k { 1. } else { 0. };
                vir[i][k] += e * truncated.map_or(
                    -delta + 2. * g[i] * g[k] / g2 + g[i] * g[k] / (2. * ALPHA),
                    |slope| slope[i][k],
                );
            }
        }
    }
    energy += cell.background(-PI / (2. * ALPHA * volume)) - (ALPHA / PI).sqrt();
    for (i, row) in vir.iter_mut().enumerate() {
        row[i] += cell.background(PI / (2. * ALPHA * volume));
    }
    (2. * energy, vir)
}

/// `v_M` of [`madelung`] in the scalar `R`, the same terms in the same order: the lattice
/// translations and the reciprocal vectors within `cutoff` are formed in `R`.
pub(super) fn madelung_in<R: MolecularReal>(cell: &FiniteCell<R>, cutoff: f64) -> R {
    use nalgebra::ComplexField;
    let alpha = R::constant(ALPHA);
    let sa = ComplexField::sqrt(alpha);
    let volume = cell.lattice.volume;
    // A float32 sum over thousands of waves adds in runs; float64 is the plain running sum.
    let mut energy = mandacaru_models::grid_xc::RunningSum::<R>::new();
    for r in cell.lattice.translations(R::constant(NUCLEAR_REACH)) {
        let d = ComplexField::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        if d < R::constant(1e-9) || d >= R::constant(NUCLEAR_REACH) {
            continue;
        }
        energy.add(R::constant(0.5) * (sa * d).erfc() / d);
    }
    for g in cell.lattice.half_space(R::constant(cutoff)) {
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let e = R::constant(4. * PI) / volume * ComplexField::exp(-g2 / (R::constant(4.) * alpha))
            / g2
            * cell.kernel_factor(g, g2);
        energy.add(e);
    }
    let background = if cell.is_isolated() {
        R::ZERO
    } else {
        -R::constant(PI) / (R::constant(2.) * alpha * volume)
    };
    R::constant(2.) * (energy.value() + (background - ComplexField::sqrt(alpha / R::constant(PI))))
}

/// What the gradient of the exchange needs, at the points.
pub(super) struct Terms<R> {
    /// Per block, the action `A_i(g)` of the exchange operator on each used band (`points x used`,
    /// real and imaginary parts), the constant of the isolated hole included.
    pub action: Vec<(DMatrix<R>, DMatrix<R>)>,
    /// `sum_ij gamma_ij Re[conj(rho_ij) V_ij]` at every point (twice the exchange energy density).
    pub density: Vec<R>,
    /// `sum_ij gamma_ij Re[conj(rho_ij) field_ij]` per atom (the potential's own motion).
    pub field: Vec<Vec<[R; 3]>>,
    /// The strain derivative of the explicit image sums of the pair Hartree energies and of the
    /// isolated-hole constant.
    pub virial: [[R; 3]; 3],
    /// The force-like terms the point sweep does not see (the motion of the auxiliary functions
    /// of a density fit, the points riding with their owners included), `dE/dR` per atom, and
    /// their strain derivative. Zero for the exact route.
    pub direct: Vec<[R; 3]>,
    pub direct_virial: [[R; 3]; 3],
    /// The action of a localized fit on the basis functions at the points (`points x functions`
    /// per block, real): `sum_nu M_{mu nu}(g) chi_nu(g)`, read by the gradient sweep where the
    /// pair route reads `action` of the bands. `None` for every other route.
    pub ao: Option<Vec<DMatrix<R>>>,
    /// The imaginary parts of `ao` (a localized fit on a k mesh: the basis functions are Bloch
    /// sums); `None` for a real `ao`.
    pub ao_im: Option<Vec<DMatrix<R>>>,
}

impl<R: MolecularReal> Solid<R> {
    /// The work of the exact exchange on the kernels (`Output::exchange_points`).
    pub(super) fn exchange_points(&self) -> usize {
        let load = |es: &Electrostatics<R>| {
            es.exchange_points
                .load(std::sync::atomic::Ordering::Relaxed)
        };
        load(&self.es) + self.screened.get().map_or(0, load)
    }

    /// The electrostatics of the exchange kernel: the Coulomb one, or the short-range one of
    /// range `omega`.
    pub(super) fn exchange_es(&self, omega: f64) -> &Electrostatics<R> {
        if omega > 0. {
            self.screened
                .get()
                .expect("the screened kernel is built before the exchange")
        } else {
            &self.es
        }
    }

    pub(super) fn mean_potential(
        es: &Electrostatics<R>,
        grid: &PeriodicGrid<R>,
        x: &[R],
    ) -> Result<Vec<R>> {
        let v = es.hartree(grid, x)?;
        let u = es.hartree_adjoint(grid, x)?;
        let half = R::constant(0.5);
        Ok(v.iter().zip(&u).map(|(a, b)| (*a + *b) * half).collect())
    }

    /// The potential of a complex pair density `(re, im)`; the imaginary part is skipped when the
    /// density is real.
    pub(super) fn pair_potential(
        es: &Electrostatics<R>,
        grid: &PeriodicGrid<R>,
        re: &[R],
        im: &[R],
    ) -> Result<(Vec<R>, Vec<R>)> {
        es.exchange_points
            .fetch_add(re.len(), std::sync::atomic::Ordering::Relaxed);
        let small = R::constant(1e-9);
        let vr = Self::mean_potential(es, grid, re)?;
        let vi = if im.iter().any(|v| v.mag() > small) {
            Self::mean_potential(es, grid, im)?
        } else {
            vec![R::ZERO; im.len()]
        };
        Ok((vr, vi))
    }

    /// [`Self::pair_potential_at`] of many pair densities in one pass over the points, with the
    /// bits of one at a time.
    pub(super) fn pair_potentials_at(
        es: &Electrostatics<R>,
        grid: &PeriodicGrid<R>,
        sweep: Option<&Symmetric>,
        pairs: &[(Vec<R>, Vec<R>)],
    ) -> Result<Vec<(Vec<R>, Vec<R>)>> {
        let small = R::constant(1e-9);
        let complex: Vec<bool> = pairs
            .iter()
            .map(|(_, im)| im.iter().any(|v| v.mag() > small))
            .collect();
        let rows: Vec<&Vec<R>> = pairs
            .iter()
            .zip(&complex)
            .flat_map(|((re, im), &c)| std::iter::once(re).chain(c.then_some(im)))
            .collect();
        // Identical densities (the real parts of the pairs (j, i) and (i, j)) are mapped once, and
        // opposite ones (their imaginary parts) too: the map is linear, so it is odd to the bit.
        let slices: Vec<&[R]> = rows.iter().map(|r| r.as_slice()).collect();
        let mut unique: Vec<usize> = vec![];
        let place: Vec<(usize, bool)> = slices
            .iter()
            .enumerate()
            .map(|(i, row)| {
                unique
                    .iter()
                    .enumerate()
                    .find_map(|(p, &u)| {
                        if slices[u] == *row {
                            Some((p, false))
                        } else if slices[u].iter().zip(*row).all(|(a, b)| *a == -*b) {
                            Some((p, true))
                        } else {
                            None
                        }
                    })
                    .unwrap_or_else(|| {
                        unique.push(i);
                        (unique.len() - 1, false)
                    })
            })
            .collect();
        let densities = DMatrix::from_fn(unique.len(), grid.len(), |p, g| slices[unique[p]][g]);
        let Some(many) = es.mean_potential_exact(grid, &densities, sweep)? else {
            return pairs
                .iter()
                .map(|(re, im)| Self::pair_potential_at(es, grid, sweep, re, im))
                .collect();
        };
        let points = many.ncols();
        es.exchange_points
            .fetch_add(points * pairs.len(), std::sync::atomic::Ordering::Relaxed);
        let row = |p: usize| {
            let (at, opposite) = place[p];
            (0..points)
                .map(|g| {
                    if opposite {
                        -many[(at, g)]
                    } else {
                        many[(at, g)]
                    }
                })
                .collect::<Vec<R>>()
        };
        let mut next = 0;
        Ok(complex
            .iter()
            .map(|&c| {
                let vr = row(next);
                let vi = if c {
                    row(next + 1)
                } else {
                    vec![R::ZERO; points]
                };
                next += 1 + usize::from(c);
                (vr, vi)
            })
            .collect())
    }

    /// [`Self::pair_potential`] at the irreducible points of `sym` only (`out[q]` at
    /// `sym.irr[q]`) when given, at every point otherwise: the mean of the Hartree map evaluated
    /// there and of its adjoint (whole grid, picked at those points).
    pub(super) fn pair_potential_at(
        es: &Electrostatics<R>,
        grid: &PeriodicGrid<R>,
        sym: Option<&Symmetric>,
        re: &[R],
        im: &[R],
    ) -> Result<(Vec<R>, Vec<R>)> {
        let Some(sym) = sym else {
            return Self::pair_potential(es, grid, re, im);
        };
        es.exchange_points
            .fetch_add(sym.irr.len(), std::sync::atomic::Ordering::Relaxed);
        let half = R::constant(0.5);
        let mean = |x: &[R]| -> Result<Vec<R>> {
            let v = es.hartree_irreducible(grid, sym, x)?;
            let u = es.hartree_adjoint(grid, x)?;
            Ok(sym
                .irr
                .iter()
                .zip(v.iter())
                .map(|(&p, v)| (*v + u[p as usize]) * half)
                .collect())
        };
        let small = R::constant(1e-9);
        let vr = mean(re)?;
        let vi = if im.iter().any(|v| v.mag() > small) {
            mean(im)?
        } else {
            vec![R::ZERO; sym.irr.len()]
        };
        Ok((vr, vi))
    }

    /// The bands the exact exchange visits: the occupied ones, and under
    /// [`Self::signed_weights`] those of negative weight too.
    pub(super) fn used_bands(&self, occupation: &[R]) -> Vec<usize> {
        let signed = self.reads_signed_weights();
        let floor = R::constant(1e-14);
        (0..occupation.len())
            .filter(|&i| occupation[i] > floor || (signed && occupation[i] < -floor))
            .collect()
    }

    pub(super) fn reads_signed_weights(&self) -> bool {
        self.signed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Runs `work` with the exact exchange reading band weights of either sign.
    pub(super) fn signed_weights<T>(&self, work: impl FnOnce() -> T) -> T {
        use std::sync::atomic::Ordering::Relaxed;
        let before = self.signed.swap(true, Relaxed);
        let out = work();
        self.signed.store(before, Relaxed);
        out
    }

    /// The exchange matrices of the blocks (the operator, not yet added to a Fock matrix) and the
    /// exchange energy, from the orbitals `coefficients` and occupations (spin degeneracy
    /// included). `fraction` is the exact-exchange fraction.
    pub(super) fn exchange_matrices(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        degeneracy: f64,
    ) -> Result<(Vec<Matrix<R>>, R)> {
        if self.fit_is_local() {
            return self.fit_local_matrices(
                coefficients,
                occupations,
                (fraction, omega),
                degeneracy,
            );
        }
        if self.fit_on_mesh() {
            return self.fit_exchange_mesh(
                coefficients,
                occupations,
                (fraction, omega),
                degeneracy,
            );
        }
        if self.exact_on_mesh() {
            return self.exact_exchange_mesh(
                coefficients,
                occupations,
                (fraction, omega),
                degeneracy,
            );
        }
        let n = self.grid.len();
        let m = self.m();
        let es = self.exchange_es(omega);
        // A screened kernel is integrable: no neutralizing background, no isolated-hole term.
        let vm = if omega > 0. {
            0.
        } else {
            madelung(&self.grid.cell, &self.es.gvectors).0
        };
        let frac = R::constant(fraction);
        let mut matrices = vec![];
        let mut energy = R::ZERO;
        for (b, c) in coefficients.iter().enumerate() {
            let (pr, pi) = self.bloch_k(0).value.bands(c);
            let used = self.used_bands(&occupations[b]);
            let mut op = Matrix::<R>::zeros(m, m);
            if self.fit_active() {
                let tables = self.fit_tables(omega)?;
                self.fit_exchange_block(
                    &tables,
                    &super::ri::Bands(vec![(pr.clone(), pi.clone())]),
                    (&occupations[b], &used),
                    (frac, R::constant(degeneracy)),
                    &mut op,
                );
            }
            for &j in used.iter().filter(|_| !self.fit_active()) {
                let nj = occupations[b][j] / R::constant(degeneracy);
                // rho_ja = conj(psi_j) psi_a for every band a, and its potential.
                let mut rho: Vec<(Vec<R>, Vec<R>)> = Vec::with_capacity(m);
                for a in 0..m {
                    let re: Vec<R> = (0..n)
                        .map(|g| pr[(g, j)] * pr[(g, a)] + pi[(g, j)] * pi[(g, a)])
                        .collect();
                    let im: Vec<R> = (0..n)
                        .map(|g| pr[(g, j)] * pi[(g, a)] - pi[(g, j)] * pr[(g, a)])
                        .collect();
                    rho.push((re, im));
                }
                let pot = Self::pair_potentials_at(es, &self.grid, None, &rho)?;
                for a in 0..m {
                    for bb in 0..m {
                        let (mut re, mut im) = (R::ZERO, R::ZERO);
                        for g in 0..n {
                            let w = self.weight[g];
                            re += w * (rho[a].0[g] * pot[bb].0[g] + rho[a].1[g] * pot[bb].1[g]);
                            im += w * (rho[a].0[g] * pot[bb].1[g] - rho[a].1[g] * pot[bb].0[g]);
                        }
                        op[(a, bb)] += Complex::new(-frac * nj * re, -frac * nj * im);
                    }
                }
            }
            // The potential of an isolated hole: a constant per unit overlap.
            for &a in &used {
                op[(a, a)] += Complex::new(
                    frac * R::constant(vm) * occupations[b][a] / R::constant(degeneracy),
                    R::ZERO,
                );
            }
            let hermitian =
                (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
            for &i in &used {
                energy += R::constant(0.5) * occupations[b][i] * hermitian[(i, i)].re;
            }
            // The operator on the basis: S C F C^dagger S.
            let s = self.one_body(b % self.kpoints.len()).0;
            matrices.push(s * c * &hermitian * c.adjoint() * s);
        }
        Ok((matrices, energy))
    }

    /// [`Self::exchange_matrices`] on the pair classes of the space group, for blocks whose
    /// occupied space is invariant under every operation (a closed-shell state, or an open-shell
    /// one whose channels each keep the group, of one k-point at Gamma): the pair densities of the
    /// occupied bands with the atomic functions and their potentials are formed at the
    /// irreducible points of the grid only, `K = sum_g U_g K_w U_g^dagger` completes the operator
    /// over the group (`U_g` the lift of the operation on the Bloch sums), and the potential's
    /// adjoint is not needed (the Hermitian part of the operator is the mean of the map and its
    /// adjoint). `None` when the solid has no such group, the kernel cannot run on the
    /// irreducible points, the k-point is not Gamma, an operation is antiunitary, or a block is
    /// not invariant.
    pub(super) fn exchange_matrices_group(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        degeneracy: f64,
    ) -> Result<Option<(Vec<Matrix<R>>, R)>> {
        let (Some(sym), Some(shells)) = (self.sym.as_ref(), self.lift_shells.as_ref()) else {
            return Ok(None);
        };
        if self.fit_active() {
            return Ok(None);
        }
        let es = self.exchange_es(omega);
        if !es.is_symmetric()
            || sym.len() < 2
            || self.full_kpoints.len() != 1
            || self.kpoints.len() != 1
            || sym.reversal.iter().any(|&r| r)
            || self.kpoints[0].fraction.iter().any(|f| f.abs() > 1e-12)
        {
            return Ok(None);
        }
        let (m, n) = (self.m(), self.grid.len());
        let lifts: Vec<Matrix<R>> = (0..sym.len())
            .map(|g| self.orbital_lift(shells, 0, g))
            .collect();
        // The density matrices of the blocks and their invariance under every operation.
        let mut densities = Vec::with_capacity(coefficients.len());
        for (c, occ) in coefficients.iter().zip(occupations) {
            let mut p = Matrix::<R>::zeros(m, m);
            for i in self.used_bands(occ) {
                p += c.column(i) * c.column(i).adjoint() * Complex::new(occ[i], R::ZERO);
            }
            let scale = p
                .iter()
                .map(|z| z.re.hyp(z.im))
                .fold(R::ZERO, |a, b| if b > a { b } else { a });
            // Set per type: 1e-9 of the density matrix, or a thousand roundoffs of the scalar.
            let limit = R::constant(1e-9).larger(R::constant(1e3) * R::EPS) * scale;
            for u in &lifts {
                let moved = u * &p * u.adjoint();
                let defect = (&moved - &p)
                    .iter()
                    .map(|z| z.re.hyp(z.im))
                    .fold(R::ZERO, |a, b| if b > a { b } else { a });
                if defect > limit {
                    return Ok(None);
                }
            }
            densities.push(p);
        }
        let vm = if omega > 0. {
            0.
        } else {
            madelung(&self.grid.cell, &self.es.gvectors).0
        };
        let frac = R::constant(fraction);
        let (pr, pi) = self.bloch_k(0).value.bands(&Matrix::<R>::identity(m, m));
        let nirr = sym.irr.len();
        let order = R::constant(sym.len() as f64);
        let share: Vec<R> = (0..nirr)
            .map(|i| self.weight[sym.irr[i] as usize] * R::constant(sym.mult[i]) / order)
            .collect();
        let s = self.one_body(0).0;
        let mut matrices = vec![];
        let mut energy = R::ZERO;
        for (b, c) in coefficients.iter().enumerate() {
            let occ = &occupations[b];
            let used = self.used_bands(occ);
            let cu = DMatrix::from_fn(c.nrows(), used.len(), |a, i| c[(a, used[i])]);
            let (ur, ui) = self.bloch_k(0).value.bands(&cu);
            let mut partial = Matrix::<R>::zeros(m, m);
            for (ji, &j) in used.iter().enumerate() {
                let nj = occ[j] / R::constant(degeneracy);
                let mut rho_re = DMatrix::<R>::zeros(nirr, m);
                let mut rho_im = DMatrix::<R>::zeros(nirr, m);
                let mut pot_re = DMatrix::<R>::zeros(nirr, m);
                let mut pot_im = DMatrix::<R>::zeros(nirr, m);
                let pairs: Vec<(Vec<R>, Vec<R>)> = (0..m)
                    .map(|a| {
                        let re = (0..n)
                            .map(|g| ur[(g, ji)] * pr[(g, a)] + ui[(g, ji)] * pi[(g, a)])
                            .collect();
                        let im = (0..n)
                            .map(|g| ur[(g, ji)] * pi[(g, a)] - ui[(g, ji)] * pr[(g, a)])
                            .collect();
                        (re, im)
                    })
                    .collect();
                let complex: Vec<bool> = pairs
                    .iter()
                    .map(|(_, im)| im.iter().any(|v| v.mag() > R::constant(1e-9)))
                    .collect();
                let rows: Vec<&Vec<R>> = pairs
                    .iter()
                    .zip(&complex)
                    .flat_map(|((re, im), &c)| std::iter::once(re).chain(c.then_some(im)))
                    .collect();
                let densities = DMatrix::from_fn(rows.len(), n, |p, g| rows[p][g]);
                let many = es.hartree_irreducible_exact(&self.grid, sym, &densities)?;
                let mut next = 0;
                // The potential of the next row, `x` its density.
                let mut potential = |x: &[R]| -> Result<Vec<R>> {
                    next += 1;
                    match &many {
                        Some(v) => Ok((0..nirr).map(|i| v[(next - 1, i)]).collect()),
                        None => es.hartree_irreducible(&self.grid, sym, x),
                    }
                };
                for (a, ((re, im), &c)) in pairs.iter().zip(&complex).enumerate() {
                    let vr = potential(re)?;
                    let vi = if c {
                        potential(im)?
                    } else {
                        vec![R::ZERO; nirr]
                    };
                    for i in 0..nirr {
                        let g = sym.irr[i] as usize;
                        rho_re[(i, a)] = re[g] * share[i];
                        rho_im[(i, a)] = im[g] * share[i];
                        pot_re[(i, a)] = vr[i];
                        pot_im[(i, a)] = vi[i];
                    }
                }
                let mre = rho_re.transpose() * &pot_re + rho_im.transpose() * &pot_im;
                let mim = rho_re.transpose() * &pot_im - rho_im.transpose() * &pot_re;
                for a in 0..m {
                    for bb in 0..m {
                        partial[(a, bb)] +=
                            Complex::new(-frac * nj * mre[(a, bb)], -frac * nj * mim[(a, bb)]);
                    }
                }
            }
            let mut op = Matrix::<R>::zeros(m, m);
            for u in &lifts {
                op += u * &partial * u.adjoint();
            }
            // The potential of an isolated hole: a constant per unit overlap, `vm S P S / g`.
            op += (s * &densities[b] * s)
                * Complex::new(frac * R::constant(vm) / R::constant(degeneracy), R::ZERO);
            let hermitian =
                (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
            for &i in &used {
                let ci = c.column(i);
                energy += R::constant(0.5) * occ[i] * (ci.adjoint() * &hermitian * ci)[(0, 0)].re;
            }
            matrices.push(hermitian);
        }
        Ok(Some((matrices, energy)))
    }

    /// The terms of the gradient of the exchange of a converged state.
    ///
    /// With `sweep` (the irreducible points of the space group, for a state invariant under it)
    /// the action, the energy density and the per-atom fields are formed at those points only (the
    /// other rows stay zero); the strain derivative of the pair Hartree energies is formed only for
    /// `stress`, on the whole grid.
    pub(super) fn exchange_terms(
        &self,
        state: &State<R>,
        sweep: Option<&Symmetric>,
        stress: bool,
    ) -> Result<Terms<R>> {
        self.exchange_terms_with(state, sweep, stress, None)
    }

    /// The terms of several states of one kernel from one set of pair solves (the strain
    /// derivative of all in the first); `None` when the states are to be solved one by one.
    pub(super) fn shared_exchange_terms(
        &self,
        states: &[&State<R>],
        stress: bool,
    ) -> Result<Option<Vec<Terms<R>>>> {
        if std::mem::size_of::<R>() != 8
            || states.is_empty()
            || self.fit_active()
            || self.exact_on_mesh()
        {
            return Ok(None);
        }
        let Some(mut span) = self.exchange_span(states)? else {
            return Ok(None);
        };
        let mut out = vec![];
        for (index, state) in states.iter().enumerate() {
            let shared = Shared {
                span: &mut span,
                state: index,
            };
            out.push(self.exchange_terms_with(state, None, stress, Some(shared))?);
        }
        if stress {
            let v = span.virial(self, self.exchange_es(states[0].exchange_omega));
            for i in 0..3 {
                for j in 0..3 {
                    out[0].virial[i][j] += v[i][j];
                }
            }
        }
        Ok(Some(out))
    }

    fn exchange_terms_with(
        &self,
        state: &State<R>,
        sweep: Option<&Symmetric>,
        stress: bool,
        mut shared: Option<Shared<'_, R>>,
    ) -> Result<Terms<R>> {
        if self.fit_active() {
            return self.fit_terms(state, sweep, stress);
        }
        if self.exact_on_mesh() {
            return self.exact_terms_mesh(
                &state.coefficients,
                &state.occupations,
                (
                    state.exchange_fraction,
                    state.exchange_omega,
                    state.degeneracy,
                ),
                stress,
            );
        }
        let n = self.grid.len();
        let points: Vec<usize> = match sweep {
            Some(s) => s.irr.iter().map(|&p| p as usize).collect(),
            None => (0..n).collect(),
        };
        let atoms = self.grid.rules.len();
        let frac = R::constant(state.exchange_fraction);
        let degeneracy = R::constant(state.degeneracy);
        let omega = state.exchange_omega;
        let es = self.exchange_es(omega);
        let (vm, vir1) = if omega > 0. {
            (0., [[0.; 3]; 3])
        } else {
            madelung(&self.grid.cell, &self.es.gvectors)
        };
        let none = vec![0.; atoms];
        let mut density = vec![R::ZERO; n];
        let mut field = vec![vec![[R::ZERO; 3]; n]; atoms];
        let mut virial = [[R::ZERO; 3]; 3];
        let mut action = vec![];
        for (b, c) in state.coefficients.iter().enumerate() {
            let used = self.used_bands(&state.occupations[b]);
            let cu = DMatrix::from_fn(c.nrows(), used.len(), |a, i| c[(a, used[i])]);
            let (pr, pi) = self.bloch_k(0).value.bands(&cu);
            let mut ar = DMatrix::<R>::zeros(n, used.len());
            let mut ai = DMatrix::<R>::zeros(n, used.len());
            for (ji, &j) in used.iter().enumerate() {
                let nj = state.occupations[b][j] / degeneracy;
                let pairs: Vec<(Vec<R>, Vec<R>)> = (0..used.len())
                    .map(|ii| {
                        let re = (0..n)
                            .map(|g| pr[(g, ji)] * pr[(g, ii)] + pi[(g, ji)] * pi[(g, ii)])
                            .collect();
                        let im = (0..n)
                            .map(|g| pr[(g, ji)] * pi[(g, ii)] - pi[(g, ji)] * pr[(g, ii)])
                            .collect();
                        (re, im)
                    })
                    .collect();
                let coefficients: Vec<Vec<Complex<R>>> = match &shared {
                    Some(s) => (0..used.len()).map(|ii| s.pair(b, ji, ii)).collect(),
                    None => vec![],
                };
                let potentials = match &shared {
                    Some(s) => coefficients.iter().map(|z| s.potential(z)).collect(),
                    None => Self::pair_potentials_at(es, &self.grid, sweep, &pairs)?,
                };
                for (ii, ((re, im), (vr, vi))) in pairs.into_iter().zip(potentials).enumerate() {
                    let fi = state.occupations[b][used[ii]];
                    let gamma = -frac * fi * nj;
                    let imaginary = im.iter().any(|v| v.mag() > R::constant(1e-9));
                    for (q, &g) in points.iter().enumerate() {
                        // A_i += -f n_j psi_j V_ji with psi_j = pr + i pi, V = vr + i vi.
                        let (xr, xi) = (
                            pr[(g, ji)] * vr[q] - pi[(g, ji)] * vi[q],
                            pr[(g, ji)] * vi[q] + pi[(g, ji)] * vr[q],
                        );
                        ar[(g, ii)] -= frac * nj * xr;
                        ai[(g, ii)] -= frac * nj * xi;
                        density[g] += gamma * (re[g] * vr[q] + im[g] * vi[q]);
                    }
                    let (f_re, f_im) = match &shared {
                        Some(s) => s.fields(&coefficients[ii]),
                        None => (
                            es.hartree_fields_at(&self.grid, &re, sweep),
                            if imaginary {
                                es.hartree_fields_at(&self.grid, &im, sweep)
                            } else {
                                vec![]
                            },
                        ),
                    };
                    for (a, f) in f_re.iter().enumerate() {
                        for (q, &g) in points.iter().enumerate() {
                            for k in 0..3 {
                                field[a][g][k] += gamma * re[g] * f[q][k];
                            }
                        }
                    }
                    if imaginary {
                        for (a, f) in f_im.iter().enumerate() {
                            for (q, &g) in points.iter().enumerate() {
                                for k in 0..3 {
                                    field[a][g][k] += gamma * im[g] * f[q][k];
                                }
                            }
                        }
                    }
                    if let (true, Some(s)) = (stress, shared.as_mut()) {
                        s.strain(gamma, &coefficients[ii], imaginary);
                    } else if stress {
                        // On the irreducible points when swept: the caller's average over the
                        // group completes the (invariant) sum over the pairs.
                        let v_re = es.virial_at(&self.grid, &re, &none, sweep);
                        let v_im = if imaginary {
                            es.virial_at(&self.grid, &im, &none, sweep)
                        } else {
                            [[R::ZERO; 3]; 3]
                        };
                        for p in 0..3 {
                            for q in 0..3 {
                                virial[p][q] += gamma * (v_re[p][q] + v_im[p][q]);
                            }
                        }
                    }
                }
                // The isolated-hole constant: a potential v_M per unit overlap of band j.
                let weight = frac * R::constant(vm) * nj;
                for &g in &points {
                    ar[(g, ji)] += weight * pr[(g, ji)];
                    ai[(g, ji)] += weight * pi[(g, ji)];
                    density[g] += state.occupations[b][j]
                        * weight
                        * (pr[(g, ji)] * pr[(g, ji)] + pi[(g, ji)] * pi[(g, ji)]);
                }
                if stress {
                    for p in 0..3 {
                        for q in 0..3 {
                            virial[p][q] +=
                                frac * state.occupations[b][j] * nj * R::constant(vir1[p][q]);
                        }
                    }
                }
            }
            action.push((ar, ai));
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
