//! The analytic forces of one excited state of a crystal at Gamma: a spin-restricted
//! (closed-shell) local-density state, Tamm-Dancoff singlet or triplet, `E = E_0 + omega`.
//!
//! The derivative is the explicit derivative of the Lagrangian of the excitation (the molecular
//! Furche-Ahlrichs construction, mapped onto the grid of the cell),
//!
//! ```text
//! L = E_0[D] + omega[C, X] + sum_ia Z_ia F_ia[C] - sum_pq W_pq (C^T S C - 1)_pq,
//! omega = sum_ab (X^T X)_ab F_ab - sum_ij (X X^T)_ij F_ij + 1/2 <T| K |T>,
//! ```
//!
//! with the transition density `T = C_o X C_v^T + C_v X^T C_o^T` and the kernel `K` (Hartree and
//! the adiabatic exchange-correlation kernel of the singlet; the exchange-correlation kernel of
//! the spin density for the triplet). Its explicit part is the fixed-density gradient `G(D)` of
//! the energy (everything the ground-state force contracts, at fixed atomic-orbital density
//! matrices) along two directions, `d/ds G(D + s P)` with the relaxed difference density
//! `P = Delta + Z` and `1/2 d^2/dt^2 G(D + t T)`, plus the overlap term of the energy-weighted
//! density `W` beyond the ground state's. Every piece is a pass of the sweep of the grid
//! ([`gradient::derivatives_sweep`]) fed by a pseudo-state whose bands are the eigenvectors of one
//! symmetric matrix of the atomic-orbital basis, with the point fields of that piece: the sweep
//! sees `sum_g w_g [s_g rho_N(g) + e_g]` at the fixed matrix `N`, and so every term of the
//! Lagrangian is a few passes. A transition density is not invariant under the space group, so
//! the sweep runs over the whole grid with no group average.
//!
//! The Z-vector `(A + B) Z = -R` is the stationarity of `L` under the occupied-virtual rotations
//! (the ground state's singlet orbital Hessian `A + B = diag(e_a - e_i) + 2 kappa`), with
//!
//! ```text
//! R = 4 F1[Delta] + 2 (X F1[T]_vv - F1[T]_oo X) + 4 F2[T, T],
//! ```
//!
//! the first-order Fock `F1` of a density change and the third-order Fock `F2` (the change of the
//! kernel's energy density along `T` under a density change, per unit change). The energy-weighted
//! density follows from the derivative of `L` under the general variation `C_q += eps C_p`
//! (`2 W_pq = d L / d eps_pq`); its occupied-occupied and virtual-virtual antisymmetric parts
//! vanish at the root and its occupied-virtual one at the solution of the Z-vector, which the
//! result reports.
use super::{real_phase, Solid, State};
use crate::atom_centered::engine::column_scaled;
use crate::atom_centered::periodic::gradient::{self, Part};
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{gemm::real_product, Result};
use nalgebra::DMatrix;

/// Two roots closer than this (Hartree) form a multiplet without a single gradient.
const DEGENERATE: f64 = 1e-6;

/// Which root of the Tamm-Dancoff problem.
#[derive(Clone, Debug)]
pub struct Request {
    /// The triplet (no Hartree change, the exchange-correlation kernel of the spin density); the
    /// singlet otherwise.
    pub triplet: bool,
    pub debug_no_hartree: bool,
    pub debug_cutoff_scale: f64,
    /// The index among the roots of that spin class, ascending.
    pub root: usize,
}

/// The excitation energy, the forces of the excited state and what the construction checks.
#[derive(Clone, Debug)]
pub struct Forces {
    /// Hartree.
    pub omega: f64,
    /// `-d(E_0 + omega)/dR` (Hartree/Bohr) per atom.
    pub forces: Vec<[f64; 3]>,
    /// The ground state's forces.
    pub ground_forces: Vec<[f64; 3]>,
    /// The Tamm-Dancoff space (`occupied x virtual`).
    pub transitions: usize,
    /// The distance (Hartree) to the nearest other root of the spin class.
    pub gap: f64,
    /// The largest antisymmetric part of the energy-weighted density in the occupied-occupied
    /// and virtual-virtual blocks (zero at a root) and in the occupied-virtual block (zero at the
    /// solution of the Z-vector).
    pub asymmetry: (f64, f64),
    /// The largest asymmetry of the kernel matrix `kappa` (the pair kernel is symmetric).
    pub kernel_asymmetry: f64,
}

type Dense<R> = DMatrix<R>;

impl<R: MolecularReal> Solid<R> {
    /// The excited-state forces of the converged Gamma `state` of a closed-shell local-density
    /// cell (module documentation).
    pub fn excited_forces(
        &self,
        basis: &Basis,
        state: &State<R>,
        functional: &str,
        request: &Request,
    ) -> Result<Forces> {
        let definition = mandacaru_models::functional(functional)?;
        let kind = definition.semilocal;
        if kind.gradient()
            || kind.meta()
            || definition.nonlocal_b.is_some()
            || state.exchange_fraction > 0.
            || self.has_hubbard()
            || self.flip.is_some()
        {
            return Err(invalid(
                "the excited-state force of a NAO-AE crystal is built for the local-density functional (no gradient, kinetic or nonlocal part, no exact exchange, no +U shell)",
            ));
        }
        if self.kpoints.len() != 1
            || self.kpoints[0].fraction.iter().any(|f| f.abs() > 1e-12)
            || state.channels != 1
            || state.degeneracy != 2.
        {
            return Err(invalid(
                "the excited-state force of a NAO-AE crystal is built at Gamma for a spin-restricted state",
            ));
        }
        let (m, n) = (self.m(), self.grid.len());
        let mut o = 0;
        for f in &state.occupations[0] {
            if *f > R::constant(1.) {
                o += 1;
            } else if *f > R::constant(1e-7) {
                return Err(invalid(
                    "the excited-state force of a crystal needs whole occupied bands (no smearing)",
                ));
            }
        }
        if o == 0 || o >= m {
            return Err(invalid(
                "the crystal has no occupied or no empty bands to excite between",
            ));
        }
        let v = m - o;
        let ov = o * v;
        if request.root >= ov {
            return Err(invalid(format!(
                "root {} requested but the Tamm-Dancoff space has {ov} transitions",
                request.root
            )));
        }
        let half = R::constant(0.5);
        let mut coefficients = state.coefficients[0].clone();
        real_phase(&mut coefficients);
        if coefficients.iter().any(|z| z.im.mag() > R::constant(1e-6)) {
            return Err(invalid(
                "the excited-state force needs real Gamma orbitals (a degenerate set mixes complex combinations)",
            ));
        }
        let c: Dense<R> = coefficients.map(|z| z.re);
        let eps = &state.eigenvalues[0];
        let bloch0 = self.bloch_k(0);
        let phi = &bloch0.value.re;
        if bloch0
            .value
            .im
            .as_ref()
            .is_some_and(|i| i.iter().any(|x| x.mag() > R::constant(1e-12)))
        {
            return Err(invalid("the Bloch sums at Gamma are not real"));
        }
        let co: Dense<R> = c.columns(0, o).into_owned();
        let cv: Dense<R> = c.columns(o, v).into_owned();

        // The grid maps: density of a symmetric matrix, matrix of a potential, Hartree potential.
        let density = |mat: &Dense<R>| -> Vec<R> {
            let mp = real_product(mat, phi);
            (0..n)
                .map(|g| (0..m).map(|a| phi[(a, g)] * mp[(a, g)]).sum::<R>())
                .collect()
        };
        let element = |field: &[R]| -> Dense<R> {
            let wv: Vec<R> = (0..n).map(|g| self.weight[g] * field[g]).collect();
            real_product(&column_scaled(phi, &wv), &phi.transpose())
        };
        let hartree = |rho: &[R]| -> Result<Vec<R>> {
            let map = self.es.hartree(&self.grid, rho)?;
            let adjoint = self.es.hartree_adjoint(&self.grid, rho)?;
            Ok(map
                .iter()
                .zip(&adjoint)
                .map(|(a, b)| (*a + *b) * half)
                .collect())
        };
        let to_mo = |x: &Dense<R>| -> Dense<R> { c.transpose() * x * &c };

        // The ground state: density matrix, density, and the second partials of the functional.
        let d_ao: Dense<R> = (&co * co.transpose()) * R::constant(2.);
        let rho0 = density(&d_ao);
        let mut live = vec![false; n];
        let mut hess = vec![[R::ZERO; 2]; n];
        for g in 0..n {
            if rho0[g] <= R::WEIGHT_CUTOFF * R::constant(request.debug_cutoff_scale) {
                continue;
            }
            let up = rho0[g] * half;
            let (_, _, h) = R::point_hessian(kind, [up, up, R::ZERO, R::ZERO, R::ZERO], false)?;
            hess[g] = [h[0][0], h[0][1]];
            live[g] = true;
        }
        let singlet = [R::ONE, R::ONE];
        let pattern = if request.triplet {
            [R::ONE, -R::ONE]
        } else {
            singlet
        };
        let with_hartree = !request.triplet && !request.debug_no_hartree;
        // First-order Fock of a symmetric density change `mat` under the spin pattern `pat`
        // (Hartree only when asked): its potential multiplies the density change of the matrix
        // `mat` in the energy, and the atomic-orbital matrix of that potential.
        let fock1 = |mat: &Dense<R>, pat: [R; 2], hart: bool| -> Result<(Dense<R>, Vec<R>)> {
            let rho = density(mat);
            let mut pot = if hart {
                hartree(&rho)?
            } else {
                vec![R::ZERO; n]
            };
            for g in 0..n {
                if !live[g] {
                    continue;
                }
                let d = [pat[0] * rho[g] * half, pat[1] * rho[g] * half];
                let va = hess[g][0] * d[0] + hess[g][1] * d[1];
                let vb = hess[g][1] * d[0] + hess[g][0] * d[1];
                pot[g] += half * (pat[0] * va + pat[1] * vb);
            }
            Ok((element(&pot), pot))
        };

        // The kernel matrices over the transitions: `kappa_ia,jb = C_i^T F1[T_jb] C_a` of the
        // singlet (the ground state's orbital Hessian is built on it) and of the class asked.
        let mut kappa_s = Dense::<R>::zeros(ov, ov);
        let mut kappa_t = Dense::<R>::zeros(ov, ov);
        for j in 0..o {
            for b in 0..v {
                let unit = Dense::<R>::from_fn(m, m, |p, q| {
                    co[(p, j)] * cv[(q, b)] + co[(q, j)] * cv[(p, b)]
                });
                let (f, _) = fock1(&unit, singlet, true)?;
                let fm = to_mo(&f);
                for i in 0..o {
                    for a in 0..v {
                        kappa_s[(i * v + a, j * v + b)] = fm[(i, o + a)];
                    }
                }
                if !with_hartree {
                    let (f, _) = fock1(&unit, pattern, false)?;
                    let fm = to_mo(&f);
                    for i in 0..o {
                        for a in 0..v {
                            kappa_t[(i * v + a, j * v + b)] = fm[(i, o + a)];
                        }
                    }
                }
            }
        }
        let mut kernel_asymmetry = R::ZERO;
        for k in [&mut kappa_s, &mut kappa_t] {
            let t = k.transpose();
            for (x, y) in k.iter().zip(t.iter()) {
                if (*x - *y).mag() > kernel_asymmetry {
                    kernel_asymmetry = (*x - *y).mag();
                }
            }
            *k = (&*k + t) * half;
        }
        let gaps: Vec<R> = (0..ov).map(|k| eps[o + k % v] - eps[k / v]).collect();
        let mut a_matrix = if !with_hartree {
            kappa_t.clone()
        } else {
            kappa_s.clone()
        };
        for k in 0..ov {
            a_matrix[(k, k)] += gaps[k];
        }
        let eigen = a_matrix.symmetric_eigen();
        let mut order: Vec<usize> = (0..ov).collect();
        order.sort_by(|&p, &q| {
            eigen.eigenvalues[p]
                .partial_cmp(&eigen.eigenvalues[q])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let root = order[request.root];
        let omega = eigen.eigenvalues[root];
        let mut gap = f64::INFINITY;
        for (position, &index) in order.iter().enumerate() {
            if position != request.root {
                gap = gap.min((eigen.eigenvalues[index] - omega).mag().report());
            }
        }
        if gap < DEGENERATE {
            return Err(invalid(format!(
                "the root {} of the crystal is degenerate (gap {gap:e} Ha): a multiplet has no single gradient",
                request.root
            )));
        }
        let x = Dense::<R>::from_fn(o, v, |i, a| eigen.eigenvectors[(i * v + a, root)]);

        // The densities of the Lagrangian in the atomic-orbital basis.
        let half_t = &co * &x * cv.transpose();
        let t_ao: Dense<R> = &half_t + half_t.transpose();
        let delta_ao: Dense<R> = &cv * (x.transpose() * &x) * cv.transpose()
            - &co * (&x * x.transpose()) * co.transpose();

        // The right-hand side of the Z-vector.
        let (f_delta, _) = fock1(&delta_ao, singlet, true)?;
        let (f_t, _) = fock1(&t_ao, pattern, with_hartree)?;
        let rho_t = density(&t_ao);
        let mut s_t = vec![R::ZERO; n];
        let mut c_t = vec![R::ZERO; n];
        let mut u_t = vec![R::ZERO; n];
        for g in 0..n {
            if !live[g] {
                continue;
            }
            let up = rho0[g] * half;
            let d = [pattern[0] * rho_t[g] * half, pattern[1] * rho_t[g] * half];
            let zero = [R::ZERO; 3];
            let (e, p) = R::point_curve(
                kind,
                [[up, d[0], R::ZERO], [up, d[1], R::ZERO], zero, zero, zero],
                false,
            )?;
            c_t[g] = e[2];
            s_t[g] = half * (pattern[0] * p[0][1] + pattern[1] * p[1][1]);
            u_t[g] = half * (p[0][2] + p[1][2]);
        }
        let f2 = element(&u_t);
        let (fd_mo, ft_mo, f2_mo) = (to_mo(&f_delta), to_mo(&f_t), to_mo(&f2));
        let f_vv = Dense::<R>::from_fn(v, v, |a, b| ft_mo[(o + a, o + b)]);
        let f_oo = Dense::<R>::from_fn(o, o, |i, j| ft_mo[(i, j)]);
        let xf = &x * &f_vv;
        let fx = &f_oo * &x;
        let rhs = Dense::<R>::from_fn(ov, 1, |k, _| {
            let (i, a) = (k / v, k % v);
            R::constant(4.) * fd_mo[(i, o + a)]
                + R::constant(4.) * f2_mo[(i, o + a)]
                + R::constant(2.) * (xf[(i, a)] - fx[(i, a)])
        });
        let mut hessian = &kappa_s * R::constant(2.);
        for k in 0..ov {
            hessian[(k, k)] += gaps[k];
        }
        let Some(factor) = hessian.cholesky() else {
            return Err(invalid(
                "the orbital Hessian of the ground state is not positive definite (the Z-vector has no solution)",
            ));
        };
        let z_flat = factor.solve(&(-rhs));
        let z = Dense::<R>::from_fn(o, v, |i, a| z_flat[(i * v + a, 0)]);

        // The relaxed difference density and the energy-weighted density beyond the ground state's.
        let z_half = &co * &z * cv.transpose();
        let p_z: Dense<R> = (&z_half + z_half.transpose()) * half;
        let p_ao: Dense<R> = &delta_ao + &p_z;
        let (f_p, _) = fock1(&p_ao, singlet, true)?;
        let fp_mo = to_mo(&f_p);
        let mut gamma = Dense::<R>::zeros(m, m);
        let xtx = x.transpose() * &x;
        let xxt = &x * x.transpose();
        for a in 0..v {
            for b in 0..v {
                gamma[(o + a, o + b)] = xtx[(a, b)];
            }
        }
        for i in 0..o {
            for j in 0..o {
                gamma[(i, j)] = -xxt[(i, j)];
            }
            for a in 0..v {
                gamma[(i, o + a)] = z[(i, a)] * half;
                gamma[(o + a, i)] = z[(i, a)] * half;
            }
        }
        let mut w2 = Dense::<R>::zeros(m, m);
        for p in 0..m {
            for q in 0..m {
                let mut value = R::constant(2.) * eps[p] * gamma[(p, q)];
                if q < o {
                    value += R::constant(4.) * (fp_mo[(p, q)] + f2_mo[(p, q)]);
                    for a in 0..v {
                        value += R::constant(2.) * x[(q, a)] * ft_mo[(p, o + a)];
                    }
                } else {
                    for i in 0..o {
                        value += R::constant(2.) * x[(i, q - o)] * ft_mo[(i, p)];
                    }
                }
                w2[(p, q)] = value;
            }
        }
        let (mut same, mut mixed) = (0f64, 0f64);
        for p in 0..m {
            for q in 0..p {
                let d = (w2[(p, q)] - w2[(q, p)]).mag() * half;
                if (p < o) == (q < o) {
                    same = same.max(d.report());
                } else {
                    mixed = mixed.max(d.report());
                }
            }
        }
        let w_sym = (&w2 + w2.transpose()) * R::constant(0.25);
        let w_ao: Dense<R> = &c * w_sym * c.transpose();

        // The passes of the sweep (module documentation).
        let pass_state = |x: &Dense<R>| -> State<R> { self.pseudo_state(x) };
        let form = |x: &Dense<R>, lambda: R| -> Result<State<R>> {
            let mut s = pass_state(x);
            let rho = density(x);
            let map = self.es.hartree(&self.grid, &rho)?;
            let adjoint = self.es.hartree_adjoint(&self.grid, &rho)?;
            s.hartree = map
                .iter()
                .zip(&adjoint)
                .map(|(a, b)| (*a + *b) * half * lambda)
                .collect();
            s.adjoint_density = rho.iter().map(|r| *r * lambda).collect();
            Ok(s)
        };
        let field = |x: &Dense<R>, scalar: Vec<R>, energy: Vec<R>| -> State<R> {
            let mut s = pass_state(x);
            s.scalar = vec![scalar];
            s.energy_density = energy;
            s
        };
        let mut states: Vec<(State<R>, Part)> = vec![(pass_state(&p_ao), Part::OneBody)];
        // The Hartree cross term `(D|P)`.
        let d_plus_p = &d_ao + &p_ao;
        states.push((form(&d_plus_p, R::ONE)?, Part::Hartree));
        states.push((form(&d_ao, -R::ONE)?, Part::Hartree));
        states.push((form(&p_ao, -R::ONE)?, Part::Hartree));
        if with_hartree {
            states.push((form(&t_ao, R::ONE)?, Part::Hartree));
        }
        // The exchange-correlation: first change along `P` and the kernel along `T`.
        let rho_p = density(&p_ao);
        let (_, v_p) = fock1(&p_ao, singlet, false)?;
        let v_xc = &state.scalar[0];
        let energy_p: Vec<R> = (0..n).map(|g| v_xc[g] * rho_p[g]).collect();
        states.push((field(&p_ao, v_xc.clone(), energy_p), Part::Field));
        let on_density: Vec<R> = (0..n).map(|g| v_p[g] + u_t[g]).collect();
        states.push((field(&d_ao, on_density, vec![R::ZERO; n]), Part::Field));
        states.push((field(&t_ao, s_t, c_t), Part::Field));
        let mut overlap = pass_state(&w_ao);
        overlap.eigenvalues = vec![overlap.occupations[0].clone()];
        overlap.occupations = vec![vec![R::ONE; m]];
        states.push((overlap, Part::Overlap));
        let passes: Vec<(&State<R>, Part)> = states.iter().map(|(s, p)| (s, *p)).collect();
        let (excited, _) = gradient::derivatives_sweep(self, &passes, basis, false, None, false)?;
        let (ground, _) = gradient::derivatives(self, state, basis, false)?;
        let forces = ground
            .iter()
            .zip(&excited)
            .map(|(g, e)| std::array::from_fn(|k| g[k] + e[k]))
            .collect();
        Ok(Forces {
            omega: omega.report(),
            forces,
            ground_forces: ground,
            transitions: ov,
            gap,
            asymmetry: (same, mixed),
            kernel_asymmetry: kernel_asymmetry.report(),
        })
    }
}

// SCRATCH-PROBE-BEGIN
impl<R: MolecularReal> Solid<R> {
    /// Scratch: the Hartree energy `1/2 (x|x)` of the symmetric matrix `x` and the force of its
    /// sweep pass at fixed `x`.
    pub fn probe_hartree_form(
        &self,
        basis: &Basis,
        x: &DMatrix<R>,
    ) -> Result<(f64, Vec<[f64; 3]>)> {
        let (m, n) = (self.m(), self.grid.len());
        let bloch0 = self.bloch_k(0);
        let phi = &bloch0.value.re;
        let mp = real_product(x, phi);
        let rho: Vec<R> = (0..n)
            .map(|g| (0..m).map(|a| phi[(a, g)] * mp[(a, g)]).sum::<R>())
            .collect();
        let map = self.es.hartree(&self.grid, &rho)?;
        let adjoint = self.es.hartree_adjoint(&self.grid, &rho)?;
        let half = R::constant(0.5);
        let energy: R = (0..n)
            .map(|g| self.weight[g] * rho[g] * (map[g] + adjoint[g]) * half)
            .sum::<R>()
            * half;
        let mut s = self.pseudo_state(x);
        s.hartree = map
            .iter()
            .zip(&adjoint)
            .map(|(a, b)| (*a + *b) * half)
            .collect();
        s.adjoint_density = rho;
        let (forces, _) =
            gradient::derivatives_sweep(self, &[(&s, Part::Hartree)], basis, false, None, false)?;
        Ok((energy.report(), forces))
    }
}
// SCRATCH-PROBE-END
