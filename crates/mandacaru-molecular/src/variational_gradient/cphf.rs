//! The coupled-perturbed Hartree-Fock solve of the orbital response: `H z = rhs` with the
//! orbital Hessian `H = (eps_a - eps_i) + A` of the Hartree-Fock reference.
//!
//! The Hessian is never read from a dense `m^4` tensor. Up to [`MATRIX_FREE_ABOVE`]
//! occupied-virtual pairs it is assembled once, factor by factor, from the occupied-virtual,
//! virtual-virtual and occupied-occupied blocks of each Coulomb factor (`(ov)^2` numbers); above
//! it the system is solved by preconditioned conjugate gradients on products `A z` built with the
//! Coulomb and exchange matrices of the factors, and `(ov)^2` is never stored. A matrix-free
//! solve that meets a Hessian that is not positive definite, or does not converge, raises.
//!
//! The solve is generic in the scalar `R` of the calculation: the tolerances a caller enters are
//! `f64` and are met at `R` where its rounding allows (`raised_tolerance`), and at `f64` they are
//! the values as entered.
use super::kernels::{coulomb_exchange, Factors};
use crate::real::MolecularReal;
use crate::{integrals::Eri, invalid};
use mandacaru_math::gemm::raised_tolerance;
use mandacaru_math::Result;
use nalgebra::{DMatrix, DVector};

/// The number of occupied-virtual pairs above which the Hessian is not stored.
pub const MATRIX_FREE_ABOVE: usize = 3000;

/// The products `H p` a matrix-free solve may take (each is one Coulomb and exchange build over
/// every factor): the preconditioned system converges in a few tens.
const MAX_ITERATIONS: usize = 300;

/// A symmetric orbital Hessian: the one trait every orbital response of the molecule solves with:
/// the CPHF of the variational gradients ([`Closed`], [`Open`], the spinor's) and
/// the Z-vector of the excited-state gradients (the singlet `A + B` of a closed shell, the
/// spin-conserving one of an unrestricted reference, the spinor's).
pub trait Hessian<R: MolecularReal = f64> {
    fn dimension(&self) -> usize;
    /// `H z`.
    fn apply(&self, z: &DVector<R>) -> Result<DVector<R>>;
    /// The orbital-energy differences, the preconditioner and the check of the diagonal.
    fn energy_gaps(&self) -> DVector<R>;
    /// The dense `H` (`dimension^2` numbers): column by column from [`Hessian::apply`] unless the
    /// Hessian assembles it cheaper.
    fn dense(&self) -> Result<DMatrix<R>> {
        let size = self.dimension();
        let mut h = DMatrix::<R>::zeros(size, size);
        for column in 0..size {
            let mut unit = DVector::zeros(size);
            unit[column] = R::ONE;
            h.set_column(column, &self.apply(&unit)?);
        }
        Ok(h)
    }
}

/// The solution of `H z = rhs` and the norm of its residual: dense LU up to
/// `matrix_free_above` pairs, conjugate gradients above.
pub fn solve<R: MolecularReal>(
    hessian: &dyn Hessian<R>,
    rhs: &DVector<R>,
    matrix_free_above: usize,
) -> Result<(DVector<R>, R)> {
    let size = hessian.dimension();
    if size == 0 {
        return Ok((DVector::zeros(0), R::ZERO));
    }
    if size <= matrix_free_above {
        let dense = hessian.dense()?;
        let symmetric = (&dense + dense.transpose()) * R::constant(0.5);
        let z = symmetric
            .clone()
            .lu()
            .solve(rhs)
            .ok_or_else(|| invalid("the CPHF orbital Hessian is singular"))?;
        let residual = (&symmetric * &z - rhs).norm();
        return Ok((z, residual));
    }
    conjugate_gradients(hessian, rhs)
}

/// What [`pcg`] reached: the solution, the relative residual `|r| / |rhs|` of the recurrence,
/// the products `H p` taken, and whether the residual met the tolerance.
pub struct Solve<R = f64> {
    pub solution: DVector<R>,
    pub residual: R,
    pub iterations: usize,
    pub converged: bool,
}

/// The one preconditioned conjugate-gradient solve of the molecule's orbital responses:
/// `H z = rhs` from `z = 0`, preconditioned by the orbital-energy differences,
/// until `|r| <= tolerance |rhs|` or `max_iterations` products. The CPHF of the variational
/// gradients and the Z-vector of the excited states both run it. Non-positive orbital-energy
/// differences, or a Hessian that is not positive along a search direction (an unstable
/// reference), raise; the caller decides what an unconverged solve means.
pub fn pcg<R: MolecularReal>(
    hessian: &dyn Hessian<R>,
    rhs: &DVector<R>,
    tolerance: R,
    max_iterations: usize,
) -> Result<Solve<R>> {
    let gaps = hessian.energy_gaps();
    if gaps.iter().any(|g| !(*g > R::ZERO)) {
        return Err(invalid(
            "an orbital response needs positive orbital-energy differences (an occupied level \
             at or above a virtual one)",
        ));
    }
    let scale = rhs.norm();
    let mut z = DVector::zeros(rhs.len());
    if scale == R::ZERO {
        return Ok(Solve {
            solution: z,
            residual: R::ZERO,
            iterations: 0,
            converged: true,
        });
    }
    let mut r = rhs.clone();
    let mut y = r.component_div(&gaps);
    let mut p = y.clone();
    let mut ry = r.dot(&y);
    let mut residual = R::ONE;
    for iteration in 1..=max_iterations {
        let hp = hessian.apply(&p)?;
        let curvature = p.dot(&hp);
        if !(curvature > R::ZERO) {
            return Err(invalid(
                "the orbital Hessian is not positive definite: the response needs a stable reference",
            ));
        }
        let alpha = ry / curvature;
        z += &p * alpha;
        r -= &hp * alpha;
        let norm = r.norm();
        residual = norm / scale;
        if norm <= tolerance * scale {
            return Ok(Solve {
                solution: z,
                residual,
                iterations: iteration,
                converged: true,
            });
        }
        y = r.component_div(&gaps);
        let next = r.dot(&y);
        p = &y + &p * (next / ry);
        ry = next;
    }
    Ok(Solve {
        solution: z,
        residual,
        iterations: max_iterations,
        converged: false,
    })
}

/// Preconditioned MINRES for symmetric (possibly indefinite) orbital response systems `H z = rhs`.
/// Used when `A + B` has negative or near-zero curvature (e.g., Kramers-doublet SOC references).
pub fn minres<R: MolecularReal>(
    hessian: &dyn Hessian<R>,
    rhs: &DVector<R>,
    tolerance: R,
    max_iterations: usize,
) -> Result<Solve<R>> {
    let gaps = hessian.energy_gaps();
    if gaps.iter().any(|g| !(*g > R::ZERO)) {
        return Err(invalid(
            "an orbital response needs positive orbital-energy differences (an occupied level \
             at or above a virtual one)",
        ));
    }
    let scale = rhs.norm();
    let n = rhs.len();
    let mut x = DVector::zeros(n);
    if scale == R::ZERO {
        return Ok(Solve {
            solution: x,
            residual: R::ZERO,
            iterations: 0,
            converged: true,
        });
    }
    let mut v_prev = DVector::zeros(n);
    let mut v_curr = rhs.clone();
    let mut z_curr = v_curr.component_div(&gaps);
    let beta1_sq = v_curr.dot(&z_curr);
    if !(beta1_sq > R::ZERO) {
        return Ok(Solve {
            solution: x,
            residual: R::ZERO,
            iterations: 0,
            converged: true,
        });
    }
    let beta1 = beta1_sq.root();
    v_curr /= beta1;
    z_curr /= beta1;
    let mut w_prev = DVector::zeros(n);
    let mut w_curr = DVector::zeros(n);
    let (mut c_old, mut s_old) = (R::ONE, R::ZERO);
    let (mut c_curr, mut s_curr) = (R::ONE, R::ZERO);
    let mut beta_prev = R::ZERO;
    let mut phi_bar = beta1;
    let tiny = R::constant(1e-30);
    for iteration in 1..=max_iterations {
        let az = hessian.apply(&z_curr)?;
        let alpha = z_curr.dot(&az);
        let mut v_next = &az - &v_curr * alpha - &v_prev * beta_prev;
        let z_next_unnorm = v_next.component_div(&gaps);
        let beta_next_sq = v_next.dot(&z_next_unnorm);
        let beta_next = if beta_next_sq > R::ZERO {
            beta_next_sq.root()
        } else {
            R::ZERO
        };
        let eps = s_old * beta_prev;
        let delta_tilde = c_old * beta_prev;
        let delta = c_curr * delta_tilde + s_curr * alpha;
        let gamma_bar = -s_curr * delta_tilde + c_curr * alpha;
        let gamma = (gamma_bar * gamma_bar + beta_next * beta_next).root();
        if gamma <= tiny {
            let r_true = (rhs - hessian.apply(&x)?).norm();
            let residual = r_true / scale;
            return Ok(Solve {
                solution: x,
                residual,
                iterations: iteration,
                converged: r_true <= tolerance * scale,
            });
        }
        let c_next = gamma_bar / gamma;
        let s_next = beta_next / gamma;
        let phi = c_next * phi_bar;
        phi_bar = -s_next * phi_bar;
        let w_next = (&z_curr - &w_curr * delta - &w_prev * eps) / gamma;
        x += &w_next * phi;
        if phi_bar.mag() <= tolerance * beta1 || iteration % 25 == 0 || iteration == max_iterations
        {
            let r_true = (rhs - hessian.apply(&x)?).norm();
            let residual = r_true / scale;
            if r_true <= tolerance * scale {
                return Ok(Solve {
                    solution: x,
                    residual,
                    iterations: iteration,
                    converged: true,
                });
            }
        }
        if beta_next <= tiny {
            break;
        }
        v_next /= beta_next;
        let z_next = z_next_unnorm / beta_next;
        v_prev = v_curr;
        v_curr = v_next;
        z_curr = z_next;
        w_prev = w_curr;
        w_curr = w_next;
        c_old = c_curr;
        s_old = s_curr;
        c_curr = c_next;
        s_curr = s_next;
        beta_prev = beta_next;
    }
    let r_true = (rhs - hessian.apply(&x)?).norm();
    let residual = r_true / scale;
    Ok(Solve {
        solution: x,
        residual,
        iterations: max_iterations,
        converged: r_true <= tolerance * scale,
    })
}

/// Preconditioned conjugate gradients ([`pcg`] to `1e-14` relative, no lower than the rounding of
/// `R` allows), the true residual checked against `1e-11` of the right-hand side (the same).
pub fn conjugate_gradients<R: MolecularReal>(
    hessian: &dyn Hessian<R>,
    rhs: &DVector<R>,
) -> Result<(DVector<R>, R)> {
    let scale = rhs.norm();
    let z = pcg(
        hessian,
        rhs,
        raised_tolerance::<R>(1e-14, 64),
        MAX_ITERATIONS,
    )?
    .solution;
    if scale == R::ZERO {
        return Ok((z, R::ZERO));
    }
    let residual = (hessian.apply(&z)? - rhs).norm();
    if residual > raised_tolerance::<R>(1e-11, 512) * scale {
        return Err(invalid(format!(
            "the matrix-free CPHF solve did not converge in {MAX_ITERATIONS} products: residual {residual:.2e} \
             against a right-hand side of {scale:.2e}"
        )));
    }
    Ok((z, residual))
}

/// A solvent's response to a change of the total density, both in the basis of its caller: the
/// change of the one-body potential it adds to every Fock matrix.
pub type Reaction<'a, R> = &'a dyn Fn(&DMatrix<R>) -> Result<DMatrix<R>>;

/// [`conjugate_gradients`] of a Hessian whose products carry a solvent's response, which is
/// resolved to the reaction field's solve and difference step: converged to `1e-9` of the
/// right-hand side and checked against `1e-7`.
pub fn resolved_conjugate_gradients<R: MolecularReal>(
    hessian: &dyn Hessian<R>,
    rhs: &DVector<R>,
) -> Result<(DVector<R>, R)> {
    let scale = rhs.norm();
    if rhs.is_empty() || scale == R::ZERO {
        return Ok((DVector::zeros(rhs.len()), R::ZERO));
    }
    let z = pcg(
        hessian,
        rhs,
        raised_tolerance::<R>(1e-9, 64),
        MAX_ITERATIONS,
    )?
    .solution;
    let residual = (hessian.apply(&z)? - rhs).norm();
    if residual > raised_tolerance::<R>(1e-7, 512) * scale {
        return Err(invalid(format!(
            "the CPHF solve with a solvent response did not converge: residual {residual:.2e} \
             against a right-hand side of {scale:.2e}"
        )));
    }
    Ok((z, residual))
}

/// The orbital Hessian of a closed-shell reference (pairs `a o + i`, spin-summed), over the
/// canonical orbitals `c` (`m x m`, orthonormal-basis coefficients) of which `o` are occupied.
pub struct Closed<'a, R: MolecularReal = f64> {
    pub eri: &'a Eri<R>,
    pub c: &'a DMatrix<R>,
    pub o: usize,
    pub energies: &'a [R],
    /// A solvent's response in the basis of `c`'s orbitals; the Hessian is then applied, never
    /// assembled.
    pub reaction: Option<Reaction<'a, R>>,
}

impl<R: MolecularReal> Hessian<R> for Closed<'_, R> {
    fn dimension(&self) -> usize {
        self.o * (self.c.ncols() - self.o)
    }

    fn apply(&self, z: &DVector<R>) -> Result<DVector<R>> {
        let (m, o) = (self.c.ncols(), self.o);
        let v = m - o;
        let mut unit = DMatrix::<R>::zeros(m, m);
        for a in 0..v {
            for i in 0..o {
                unit[(o + a, i)] = R::constant(2.) * z[a * o + i];
                unit[(i, o + a)] = R::constant(2.) * z[a * o + i];
            }
        }
        let (j, k) = coulomb_exchange(self.eri, self.c, &unit);
        let mut response = j - k * R::constant(0.5);
        if let Some(reaction) = self.reaction {
            response += reaction(&unit)?;
        }
        Ok(DVector::from_fn(o * v, |ai, _| {
            let (a, i) = (ai / o, ai % o);
            response[(o + a, i)] + (self.energies[o + a] - self.energies[i]) * z[ai]
        }))
    }

    fn energy_gaps(&self) -> DVector<R> {
        let (m, o) = (self.c.ncols(), self.o);
        DVector::from_fn(o * (m - o), |ai, _| {
            self.energies[o + ai / o] - self.energies[ai % o]
        })
    }

    fn dense(&self) -> Result<DMatrix<R>> {
        let (m, o) = (self.c.ncols(), self.o);
        let v = m - o;
        let co = self.c.columns(0, o).into_owned();
        let cv = self.c.columns(o, v).into_owned();
        let factors = Factors::new(self.eri)?;
        let mut h = DMatrix::<R>::zeros(o * v, o * v);
        // H[(a i), (b j)] = 4 (ai|bj) - (ab|ij) - (aj|ib), per factor from its blocks.
        factors.blocks(&[(&co, &cv), (&cv, &cv), (&co, &co)], |weight, blocks| {
            let (ov, vv, oo) = (&blocks[0], &blocks[1], &blocks[2]);
            for b in 0..v {
                for j in 0..o {
                    let column = b * o + j;
                    for a in 0..v {
                        for i in 0..o {
                            h[(a * o + i, column)] += weight
                                * (R::constant(4.) * ov[(i, a)] * ov[(j, b)]
                                    - vv[(a, b)] * oo[(i, j)]
                                    - ov[(j, a)] * ov[(i, b)]);
                        }
                    }
                }
            }
        });
        for b in 0..v {
            for j in 0..o {
                h[(b * o + j, b * o + j)] += self.energies[o + b] - self.energies[j];
            }
        }
        Ok(h)
    }
}

/// The orbital Hessian of an unrestricted reference over both spins' occupied-virtual rotations:
/// pairs `(s, a, i)` ordered by spin, then virtual `a` (from `nocc[s]`), then occupied `i`.
/// `c[s]` are the spin orbitals (`m x m`, orthonormal-basis coefficients), `energies[s]` theirs.
pub struct Open<'a, R: MolecularReal = f64> {
    pub eri: &'a Eri<R>,
    pub c: [&'a DMatrix<R>; 2],
    pub nocc: [usize; 2],
    pub energies: [&'a [R]; 2],
    /// A solvent's response in the orthonormal basis.
    pub reaction: Option<Reaction<'a, R>>,
}

impl<R: MolecularReal> Open<'_, R> {
    fn m(&self) -> usize {
        self.c[0].ncols()
    }

    /// `(spin, a, i)` of every row, `a` an absolute orbital index.
    pub fn pairs(&self) -> Vec<(usize, usize, usize)> {
        (0..2)
            .flat_map(|s| {
                (self.nocc[s]..self.m())
                    .flat_map(move |a| (0..self.nocc[s]).map(move |i| (s, a, i)))
            })
            .collect()
    }
}

impl<R: MolecularReal> Hessian<R> for Open<'_, R> {
    fn dimension(&self) -> usize {
        (0..2)
            .map(|s| self.nocc[s] * (self.m() - self.nocc[s]))
            .sum()
    }

    fn apply(&self, z: &DVector<R>) -> Result<DVector<R>> {
        let m = self.m();
        let pairs = self.pairs();
        let mut delta = [DMatrix::<R>::zeros(m, m), DMatrix::<R>::zeros(m, m)];
        for (row, &(s, a, i)) in pairs.iter().enumerate() {
            delta[s][(a, i)] = z[row];
            delta[s][(i, a)] = z[row];
        }
        let responses: Vec<(DMatrix<R>, DMatrix<R>)> = (0..2)
            .map(|s| coulomb_exchange(self.eri, self.c[s], &delta[s]))
            .collect();
        // J(D_a + D_b) in the orthonormal basis: each spin's J is in its own orbital basis.
        let mut coulomb = DMatrix::<R>::zeros(m, m);
        for s in 0..2 {
            coulomb += self.c[s] * &responses[s].0 * self.c[s].transpose();
        }
        if let Some(reaction) = self.reaction {
            let total = self.c[0] * &delta[0] * self.c[0].transpose()
                + self.c[1] * &delta[1] * self.c[1].transpose();
            coulomb += reaction(&total)?;
        }
        let local: Vec<DMatrix<R>> = (0..2)
            .map(|s| self.c[s].tr_mul(&coulomb) * self.c[s] - &responses[s].1)
            .collect();
        Ok(DVector::from_fn(pairs.len(), |row, _| {
            let (s, a, i) = pairs[row];
            local[s][(a, i)] + (self.energies[s][a] - self.energies[s][i]) * z[row]
        }))
    }

    fn energy_gaps(&self) -> DVector<R> {
        let pairs = self.pairs();
        DVector::from_fn(pairs.len(), |row, _| {
            let (s, a, i) = pairs[row];
            self.energies[s][a] - self.energies[s][i]
        })
    }

    fn dense(&self) -> Result<DMatrix<R>> {
        let m = self.m();
        let pairs = self.pairs();
        let size = pairs.len();
        let offsets = [0, self.nocc[0] * (m - self.nocc[0])];
        let sets: Vec<(DMatrix<R>, DMatrix<R>)> = (0..2)
            .map(|s| {
                (
                    self.c[s].columns(0, self.nocc[s]).into_owned(),
                    self.c[s]
                        .columns(self.nocc[s], m - self.nocc[s])
                        .into_owned(),
                )
            })
            .collect();
        let factors = Factors::new(self.eri)?;
        let mut h = DMatrix::<R>::zeros(size, size);
        let layout =
            |s: usize, a: usize, i: usize| offsets[s] + (a - self.nocc[s]) * self.nocc[s] + i;
        let blocks = [
            (&sets[0].0, &sets[0].1),
            (&sets[1].0, &sets[1].1),
            (&sets[0].1, &sets[0].1),
            (&sets[0].0, &sets[0].0),
            (&sets[1].1, &sets[1].1),
            (&sets[1].0, &sets[1].0),
        ];
        // H[(s a i), (t b j)] = 2 (a_s i_s | b_t j_t) - delta_st [(a b|j i) + (a j|b i)].
        factors.blocks(&blocks, |weight, b| {
            let ov = [&b[0], &b[1]];
            let vv = [&b[2], &b[4]];
            let oo = [&b[3], &b[5]];
            for s in 0..2 {
                for t in 0..2 {
                    for a in self.nocc[s]..m {
                        for i in 0..self.nocc[s] {
                            let row = layout(s, a, i);
                            let (ua, ui) = (a - self.nocc[s], i);
                            for bb in self.nocc[t]..m {
                                for j in 0..self.nocc[t] {
                                    let (ub, uj) = (bb - self.nocc[t], j);
                                    let mut value =
                                        R::constant(2.) * ov[s][(ui, ua)] * ov[t][(uj, ub)];
                                    if s == t {
                                        value -= vv[s][(ua, ub)] * oo[s][(ui, uj)]
                                            + ov[s][(uj, ua)] * ov[s][(ui, ub)];
                                    }
                                    h[(row, layout(t, bb, j))] += weight * value;
                                }
                            }
                        }
                    }
                }
            }
        });
        for (row, &(s, a, i)) in pairs.iter().enumerate() {
            h[(row, row)] += self.energies[s][a] - self.energies[s][i];
        }
        Ok(h)
    }
}
