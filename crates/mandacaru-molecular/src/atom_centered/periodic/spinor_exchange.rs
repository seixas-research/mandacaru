//! Exact exchange of a spinor (noncollinear, spin-orbit) crystal at one k-point. The exchange of
//! spinor orbitals couples the spin-summed pair densities `sum_s conj(psi_js) psi_as`, so each
//! pair density is the density of the lattice multipole/Ewald Hartree map exactly as in the
//! collinear route (`exchange`), the operator acts on both components of a spinor, and every band
//! carries one electron (no spin degeneracy).
use super::ewald::Electrostatics;
use super::exchange::{madelung, Terms};
use super::grid::Symmetric;
use super::ri::Bands;
use super::solid::Solid;
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

/// The pair densities mapped in one pass (more only when one band has more).
const TOGETHER_PAIRS: usize = 64;
/// The bytes the fields of those densities may hold at once.
const FIELD_BYTES: usize = 256 << 20;

/// The values of the up and down components of spinors at the points:
/// `(up_re, up_im, down_re, down_im)`, each `points x bands`.
type Components<R> = (DMatrix<R>, DMatrix<R>, DMatrix<R>, DMatrix<R>);

/// `blockdiag(a, a)`.
pub(super) fn doubled<R: MolecularReal>(a: &Matrix<R>) -> Matrix<R> {
    let m = a.nrows();
    let mut out = Matrix::<R>::zeros(2 * m, 2 * m);
    out.view_mut((0, 0), (m, m)).copy_from(a);
    out.view_mut((m, m), (m, m)).copy_from(a);
    out
}

/// The spin part `i sigma_y` of time reversal on the `2m` spinor coefficients (`T = i sigma_y K`).
pub(in crate::atom_centered::periodic) fn time_reversal_spin<R: MolecularReal>(
    m: usize,
) -> Matrix<R> {
    Matrix::<R>::from_fn(2 * m, 2 * m, |r, c| {
        if r < m && c == r + m {
            Complex::new(R::ONE, R::ZERO)
        } else if r >= m && c + m == r {
            Complex::new(-R::ONE, R::ZERO)
        } else {
            Complex::new(R::ZERO, R::ZERO)
        }
    })
}

impl<R: MolecularReal> Solid<R> {
    fn spinor_values(&self, block: usize, c: &Matrix<R>) -> Components<R> {
        let m = c.nrows() / 2;
        let up = DMatrix::from_fn(m, c.ncols(), |a, i| c[(a, i)]);
        let dn = DMatrix::from_fn(m, c.ncols(), |a, i| c[(m + a, i)]);
        let bloch_b = self.bloch_k(block);
        let (ur, ui) = bloch_b.value.bands(&up);
        let (vr, vi) = bloch_b.value.bands(&dn);
        (ur, ui, vr, vi)
    }

    /// The pair density `conj(psi_j) psi_a` summed over the two components.
    fn spinor_pair(v: &Components<R>, j: usize, a: usize) -> (Vec<R>, Vec<R>) {
        let n = v.0.nrows();
        let mut re = Vec::with_capacity(n);
        let mut im = Vec::with_capacity(n);
        for g in 0..n {
            let (ujr, uji, djr, dji) = (v.0[(g, j)], v.1[(g, j)], v.2[(g, j)], v.3[(g, j)]);
            let (uar, uai, dar, dai) = (v.0[(g, a)], v.1[(g, a)], v.2[(g, a)], v.3[(g, a)]);
            re.push(ujr * uar + uji * uai + djr * dar + dji * dai);
            im.push(ujr * uai - uji * uar + djr * dai - dji * dar);
        }
        (re, im)
    }

    /// The exact-exchange operators (`2m x 2m` on the spinor basis) of the spinor bands
    /// `coefficients` (one electron per band) and the exchange energy, one k-point per block.
    pub(super) fn spinor_exchange_matrices(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
    ) -> Result<(Vec<Matrix<R>>, R)> {
        if self.fit_is_local() {
            return self.spinor_fit_local_matrices(coefficients, occupations, (fraction, omega));
        }
        if self.fit_on_mesh() {
            // The fit on the k mesh itself: one block per k-point, every pair of k-points.
            let all: Vec<Vec<(DMatrix<R>, DMatrix<R>)>> = coefficients
                .iter()
                .enumerate()
                .map(|(b, c)| {
                    let v = self.spinor_values(b, c);
                    vec![(v.0, v.1), (v.2, v.3)]
                })
                .collect();
            return self.fit_exchange_mesh_of(
                &all,
                coefficients,
                occupations,
                (fraction, omega),
                1.,
            );
        }
        if self.exact_on_mesh() {
            return self.exact_exchange_mesh(coefficients, occupations, (fraction, omega), 1.);
        }
        let n = self.grid.len();
        let es = self.exchange_es(omega);
        let vm = if omega > 0. {
            0.
        } else {
            madelung(&self.grid.cell, &self.es.gvectors).0
        };
        let frac = R::constant(fraction);
        let mut matrices = vec![];
        let mut energy = R::ZERO;
        for (b, c) in coefficients.iter().enumerate() {
            let m2 = c.nrows();
            let values = self.spinor_values(b, c);
            let used = self.used_bands(&occupations[b]);
            let mut op = Matrix::<R>::zeros(m2, m2);
            if self.fit_active() {
                let tables = self.fit_tables(omega)?;
                let bands = Bands(vec![
                    (values.0.clone(), values.1.clone()),
                    (values.2.clone(), values.3.clone()),
                ]);
                self.fit_exchange_block(
                    &tables,
                    &bands,
                    (&occupations[b], &used),
                    (frac, R::ONE),
                    &mut op,
                );
            }
            // The pairs of many bands at once: they share the geometry of the map, and the pairs
            // (j, a) and (a, j) of occupied bands are one real density and one odd one. A pair
            // holds eight fields of the points here and in the map.
            let pairs_held = TOGETHER_PAIRS.max(FIELD_BYTES / (64 * n.max(1)));
            let together = (pairs_held / m2.max(1)).max(1);
            let banded: &[usize] = if self.fit_active() { &[] } else { &used };
            for group in banded.chunks(together) {
                let pairs: Vec<(Vec<R>, Vec<R>)> = group
                    .iter()
                    .flat_map(|&j| (0..m2).map(move |a| (j, a)))
                    .map(|(j, a)| Self::spinor_pair(&values, j, a))
                    .collect();
                let potentials = Self::pair_potentials_at(es, &self.grid, None, &pairs)?;
                for (at, &j) in group.iter().enumerate() {
                    let nj = occupations[b][j];
                    let mut rho_re = DMatrix::<R>::zeros(n, m2);
                    let mut rho_im = DMatrix::<R>::zeros(n, m2);
                    let mut pot_re = DMatrix::<R>::zeros(n, m2);
                    let mut pot_im = DMatrix::<R>::zeros(n, m2);
                    let own = at * m2..(at + 1) * m2;
                    for (a, ((re, im), (vr, vi))) in
                        pairs[own.clone()].iter().zip(&potentials[own]).enumerate()
                    {
                        for g in 0..n {
                            rho_re[(g, a)] = re[g] * self.weight[g];
                            rho_im[(g, a)] = im[g] * self.weight[g];
                            pot_re[(g, a)] = vr[g];
                            pot_im[(g, a)] = vi[g];
                        }
                    }
                    // sum_g w conj(rho_a) V_b.
                    let mre = rho_re.transpose() * &pot_re + rho_im.transpose() * &pot_im;
                    let mim = rho_re.transpose() * &pot_im - rho_im.transpose() * &pot_re;
                    for a in 0..m2 {
                        for bb in 0..m2 {
                            op[(a, bb)] +=
                                Complex::new(-frac * nj * mre[(a, bb)], -frac * nj * mim[(a, bb)]);
                        }
                    }
                }
            }
            // The potential of an isolated hole: a constant per unit overlap.
            for &a in &used {
                op[(a, a)] += Complex::new(frac * R::constant(vm) * occupations[b][a], R::ZERO);
            }
            let hermitian =
                (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
            for &i in &used {
                energy += R::constant(0.5) * occupations[b][i] * hermitian[(i, i)].re;
            }
            let s = doubled(self.one_body(b % self.kpoints.len()).0);
            matrices.push(&s * c * &hermitian * c.adjoint() * &s);
        }
        Ok((matrices, energy))
    }

    /// The Hartree potential at the irreducible points of `sym` of every complex pair density (the
    /// imaginary part zero where it is negligible), the densities together through one pass.
    fn irreducible_potentials(
        &self,
        es: &Electrostatics<R>,
        sym: &Symmetric,
        pairs: &[(Vec<R>, Vec<R>)],
    ) -> Result<Vec<(Vec<R>, Vec<R>)>> {
        let nirr = sym.irr.len();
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
        es.exchange_points
            .fetch_add(nirr * pairs.len(), std::sync::atomic::Ordering::Relaxed);
        let densities = DMatrix::from_fn(rows.len(), self.grid.len(), |p, g| rows[p][g]);
        let many = es.hartree_irreducible_exact(&self.grid, sym, &densities)?;
        let one = |p: usize| -> Result<Vec<R>> {
            match &many {
                Some(v) => Ok((0..nirr).map(|i| v[(p, i)]).collect()),
                // The cached tables of the images: one density at a time.
                None => es.hartree_irreducible(&self.grid, sym, rows[p]),
            }
        };
        let mut next = 0;
        let mut out = Vec::with_capacity(pairs.len());
        for &c in &complex {
            let vr = one(next)?;
            let vi = if c {
                one(next + 1)?
            } else {
                vec![R::ZERO; nirr]
            };
            next += 1 + usize::from(c);
            out.push((vr, vi));
        }
        Ok(out)
    }

    /// [`Self::spinor_exchange_matrices`] on the pair classes of the space group, for a state whose
    /// occupied space is invariant under every operation (a closed-shell, time-reversal
    /// invariant spinor state of one k-point at Gamma): the pair densities of the occupied bands
    /// with the atomic spinor functions and their potentials are formed at the irreducible points
    /// of the grid only, `K = sum_g U_g K_w U_g^dagger` completes the operator over the group
    /// (`U_g` the lift of the operation on the Bloch sums), and the potential's adjoint is not
    /// needed (the Hermitian part of the operator is the mean of the map and its adjoint).
    /// `None` when the solid has no such group, the kernel cannot run on the irreducible points,
    /// the k-point is not Gamma, an operation is antiunitary, or the state is not invariant.
    pub(super) fn spinor_exchange_matrices_group(
        &self,
        data: Option<&super::solid::blocks::DoubleGroup>,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
    ) -> Result<Option<(Vec<Matrix<R>>, R)>> {
        let (Some(data), Some(sym)) = (data, self.sym.as_ref()) else {
            return Ok(None);
        };
        if self.fit_active() {
            return Ok(None);
        }
        let es = self.exchange_es(omega);
        if !es.is_symmetric()
            || self.full_kpoints.len() != 1
            || coefficients.len() != 1
            || self.kpoints[0].fraction.iter().any(|f| f.abs() > 1e-12)
        {
            return Ok(None);
        }
        let c = &coefficients[0];
        let occ = &occupations[0];
        let (m2, n) = (c.nrows(), self.grid.len());
        let m = m2 / 2;
        let used = self.used_bands(occ);
        // The density matrix of the occupied space and its invariance under every operation.
        let mut p = Matrix::<R>::zeros(m2, m2);
        for &i in &used {
            p += c.column(i) * c.column(i).adjoint() * Complex::new(occ[i], R::ZERO);
        }
        let scale = p
            .iter()
            .map(|z| z.re.hyp(z.im))
            .fold(R::ZERO, |a, b| if b > a { b } else { a });
        // Set per type: 1e-9 of the density matrix, or a thousand roundoffs of the scalar.
        let limit = R::constant(1e-9).larger(R::constant(1e3) * R::EPS) * scale;
        // An antiunitary operation (the operation combined with time reversal, `U_g (i sigma_y) K`
        // on the coefficients of the real Bloch sums at Gamma) leaves the density matrix invariant
        // as `U p^* U^dagger = p` and completes the operator with the conjugate of the wedge sum.
        let conjugate = p.map(|z| z.conj());
        let mut lifts: Vec<(Matrix<R>, bool)> = Vec::with_capacity(sym.len());
        for g in 0..sym.len() {
            let anti = sym.reversal[g];
            let mut found = None;
            for adjoint in [false, true] {
                let mut u = self.bloch_lift(data, 0, g, adjoint);
                if anti {
                    u *= time_reversal_spin::<R>(m);
                }
                let moved = if anti {
                    &u * &conjugate * u.adjoint()
                } else {
                    &u * &p * u.adjoint()
                };
                let defect = (&moved - &p)
                    .iter()
                    .map(|z| z.re.hyp(z.im))
                    .fold(R::ZERO, |a, b| if b > a { b } else { a });
                if defect <= limit {
                    found = Some(u);
                    break;
                }
            }
            match found {
                Some(u) => lifts.push((u, anti)),
                None => return Ok(None),
            }
        }
        let vm = if omega > 0. {
            0.
        } else {
            madelung(&self.grid.cell, &self.es.gvectors).0
        };
        let frac = R::constant(fraction);
        let cu = DMatrix::from_fn(m2, used.len(), |a, i| c[(a, used[i])]);
        let values = self.spinor_values(0, &cu);
        let (pr, pi) = self.bloch_k(0).value.bands(&Matrix::<R>::identity(m, m));
        let nirr = sym.irr.len();
        let order = R::constant(sym.len() as f64);
        let share: Vec<R> = (0..nirr)
            .map(|i| self.weight[sym.irr[i] as usize] * R::constant(sym.mult[i]) / order)
            .collect();
        let mut partial = Matrix::<R>::zeros(m2, m2);
        for (ji, &j) in used.iter().enumerate() {
            let nj = occ[j];
            let mut rho_re = DMatrix::<R>::zeros(nirr, m2);
            let mut rho_im = DMatrix::<R>::zeros(nirr, m2);
            let mut pot_re = DMatrix::<R>::zeros(nirr, m2);
            let mut pot_im = DMatrix::<R>::zeros(nirr, m2);
            let pairs: Vec<(Vec<R>, Vec<R>)> = (0..m2)
                .map(|a| {
                    let (mu, up) = (a % m, a < m);
                    let (ur, ui) = if up {
                        (&values.0, &values.1)
                    } else {
                        (&values.2, &values.3)
                    };
                    let re = (0..n)
                        .map(|g| ur[(g, ji)] * pr[(g, mu)] + ui[(g, ji)] * pi[(g, mu)])
                        .collect();
                    let im = (0..n)
                        .map(|g| ur[(g, ji)] * pi[(g, mu)] - ui[(g, ji)] * pr[(g, mu)])
                        .collect();
                    (re, im)
                })
                .collect();
            let potentials = self.irreducible_potentials(es, sym, &pairs)?;
            for (a, ((re, im), (vr, vi))) in pairs.iter().zip(&potentials).enumerate() {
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
            for a in 0..m2 {
                for b in 0..m2 {
                    partial[(a, b)] +=
                        Complex::new(-frac * nj * mre[(a, b)], -frac * nj * mim[(a, b)]);
                }
            }
        }
        let mut op = Matrix::<R>::zeros(m2, m2);
        let partial_conjugate = partial.map(|z| z.conj());
        for (u, anti) in &lifts {
            if *anti {
                op += u * &partial_conjugate * u.adjoint();
            } else {
                op += u * &partial * u.adjoint();
            }
        }
        // The potential of an isolated hole: a constant per unit overlap, `vm S P S`.
        let s = doubled(self.one_body(0).0);
        op += (&s * &p * &s) * Complex::new(frac * R::constant(vm), R::ZERO);
        let hermitian = (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
        let mut energy = R::ZERO;
        for &i in &used {
            let ci = c.column(i);
            energy += R::constant(0.5) * occ[i] * (ci.adjoint() * &hermitian * ci)[(0, 0)].re;
        }
        Ok(Some((vec![hermitian], energy)))
    }

    /// The terms of the gradient of the exchange of a converged spinor state. `action` holds two
    /// blocks per k-point (the up and the down component of the exchange operator acting on every
    /// band in use).
    pub(super) fn spinor_exchange_terms(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        sweep: Option<&Symmetric>,
        stress: bool,
    ) -> Result<Terms<R>> {
        if self.fit_is_local() {
            return self.spinor_fit_local_terms(
                coefficients,
                occupations,
                (fraction, omega),
                sweep,
                stress,
            );
        }
        if self.fit_on_mesh() {
            return self.fit_terms_mesh_of(
                coefficients,
                occupations,
                (fraction, omega, 1.),
                stress,
            );
        }
        if self.fit_active() {
            let blocks: Vec<(Bands<R>, Vec<R>)> = coefficients
                .iter()
                .enumerate()
                .map(|(b, c)| {
                    let used = self.used_bands(&occupations[b]);
                    let cu = DMatrix::from_fn(c.nrows(), used.len(), |a, i| c[(a, used[i])]);
                    let v = self.spinor_values(b, &cu);
                    let occ = used.iter().map(|&i| occupations[b][i]).collect();
                    (Bands(vec![(v.0, v.1), (v.2, v.3)]), occ)
                })
                .collect();
            return self.fit_terms_of(&blocks, (fraction, omega, 1.), sweep, stress);
        }
        if self.exact_on_mesh() {
            return self.exact_terms_mesh(coefficients, occupations, (fraction, omega, 1.), stress);
        }
        let n = self.grid.len();
        let points: Vec<usize> = match sweep {
            Some(s) => s.irr.iter().map(|&p| p as usize).collect(),
            None => (0..n).collect(),
        };
        let atoms = self.grid.rules.len();
        let frac = R::constant(fraction);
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
        for (b, c) in coefficients.iter().enumerate() {
            let used = self.used_bands(&occupations[b]);
            let cu = DMatrix::from_fn(c.nrows(), used.len(), |a, i| c[(a, used[i])]);
            let values = self.spinor_values(b, &cu);
            let mut ar = [
                DMatrix::<R>::zeros(n, used.len()),
                DMatrix::<R>::zeros(n, used.len()),
            ];
            let mut ai = ar.clone();
            let comp = |s: usize, g: usize, j: usize| -> (R, R) {
                if s == 0 {
                    (values.0[(g, j)], values.1[(g, j)])
                } else {
                    (values.2[(g, j)], values.3[(g, j)])
                }
            };
            // The pairs of a few bands at once (their potentials and fields): they share the
            // geometry of the map, and the real parts of (j, i) and (i, j) are one density.
            let bands = used.len();
            let density_bytes = points.len() * atoms * std::mem::size_of::<[R; 3]>();
            let together = (TOGETHER_PAIRS / bands.max(1))
                .min(FIELD_BYTES / (2 * bands.max(1) * density_bytes.max(1)))
                .max(1);
            // One density at a time where the fields of one band would not fit.
            let batched = 2 * bands * density_bytes <= FIELD_BYTES;
            let mut group_pairs: Vec<(Vec<R>, Vec<R>)> = vec![];
            let mut group_potentials: Vec<(Vec<R>, Vec<R>)> = vec![];
            let mut group_fields = vec![];
            for (ji, &j) in used.iter().enumerate() {
                let nj = occupations[b][j];
                if ji % together == 0 {
                    group_pairs = (ji..bands.min(ji + together))
                        .flat_map(|j| (0..bands).map(move |i| (j, i)))
                        .map(|(j, i)| Self::spinor_pair(&values, j, i))
                        .collect();
                    group_potentials =
                        Self::pair_potentials_at(es, &self.grid, sweep, &group_pairs)?;
                    if batched {
                        let densities: Vec<&[R]> = group_pairs
                            .iter()
                            .flat_map(|(re, im)| {
                                let imaginary = im.iter().any(|v| v.mag() > R::constant(1e-9));
                                std::iter::once(re.as_slice())
                                    .chain(imaginary.then_some(im.as_slice()))
                            })
                            .collect();
                        group_fields = es.hartree_fields_many_at(&self.grid, &densities, sweep);
                        group_fields.reverse();
                    }
                }
                let at = (ji % together) * bands;
                let pairs = &group_pairs[at..at + bands];
                let potentials = &group_potentials[at..at + bands];
                for (ii, &i) in used.iter().enumerate() {
                    let fi = occupations[b][i];
                    let (re, im) = &pairs[ii];
                    let (vr, vi) = &potentials[ii];
                    let gamma = -frac * fi * nj;
                    let imaginary = im.iter().any(|v| v.mag() > R::constant(1e-9));
                    // In the order the densities of the group were listed.
                    let mut fields_of = |rho: &[R]| {
                        if batched {
                            group_fields.pop().expect("one set of fields per density")
                        } else {
                            es.hartree_fields_at(&self.grid, rho, sweep)
                        }
                    };
                    for (q, &g) in points.iter().enumerate() {
                        for s in 0..2 {
                            let (pr, pi) = comp(s, g, ji);
                            ar[s][(g, ii)] -= frac * nj * (pr * vr[q] - pi * vi[q]);
                            ai[s][(g, ii)] -= frac * nj * (pr * vi[q] + pi * vr[q]);
                        }
                        density[g] += gamma * (re[g] * vr[q] + im[g] * vi[q]);
                    }
                    for (a, f) in fields_of(re).iter().enumerate() {
                        for (q, &g) in points.iter().enumerate() {
                            for k in 0..3 {
                                field[a][g][k] += gamma * re[g] * f[q][k];
                            }
                        }
                    }
                    if imaginary {
                        for (a, f) in fields_of(im).iter().enumerate() {
                            for (q, &g) in points.iter().enumerate() {
                                for k in 0..3 {
                                    field[a][g][k] += gamma * im[g] * f[q][k];
                                }
                            }
                        }
                    }
                    if stress {
                        // On the irreducible points when swept: the caller's average over the
                        // group completes the (invariant) sum over the pairs.
                        let v_re = es.virial_at(&self.grid, re, &none, sweep);
                        let v_im = if imaginary {
                            es.virial_at(&self.grid, im, &none, sweep)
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
                    let mut norm = R::ZERO;
                    for s in 0..2 {
                        let (pr, pi) = comp(s, g, ji);
                        ar[s][(g, ji)] += weight * pr;
                        ai[s][(g, ji)] += weight * pi;
                        norm += pr * pr + pi * pi;
                    }
                    density[g] += occupations[b][j] * weight * norm;
                }
                if stress {
                    for p in 0..3 {
                        for q in 0..3 {
                            virial[p][q] += frac * occupations[b][j] * nj * R::constant(vir1[p][q]);
                        }
                    }
                }
            }
            let [ar0, ar1] = ar;
            let [ai0, ai1] = ai;
            action.push((ar0, ai0));
            action.push((ar1, ai1));
        }
        Ok(Terms {
            action,
            density,
            field,
            virial,
            direct: vec![[R::ZERO; 3]; self.grid.rules.len()],
            direct_virial: [[R::ZERO; 3]; 3],
            ao: None,
            ao_im: None,
        })
    }
}
