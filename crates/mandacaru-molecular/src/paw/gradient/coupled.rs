//! The screened hybrid's pieces of an excited-state gradient: the
//! explicit derivatives of its quadratic exact exchange and of its spheres along the directions
//! of the Lagrangian, at fixed raw-AO densities.
//!
//! The exchange part of the Lagrangian is a sum of exchange forms of different densities (the
//! reference with the relaxed difference, the symmetric and the imaginary transition densities),
//! none of them idempotent. Each is a Hermitian matrix `X = sum_k lambda_k phi_k phi_k^+` (signed
//! weights; complex orbitals for the imaginary direction), and every product of two of them is
//!
//! ```text
//! E = -(a/2) sum_kl c_kl (rho_kl | rho_lk),   rho_kl = conj(phi_k) phi_l + sum_A Q^A_kl g_A,
//! ```
//!
//! with real symmetric couplings `c_kl` (`lambda_k mu_l` between the orbitals of two densities,
//! zero between spins) and the screened one-center tensor in the projections. This is the spinor
//! exchange of [`super::spinor_screened`] with one component and the couplings in every pair
//! sum; the frozen one-body term and the polarization of the spheres, which are not exchange
//! forms, are [`Setup::hybrid_sphere_derivative`].
use super::{compensation, projections, Contribution, Occupied, SpinorExchange};
use crate::{paw::invalid, paw::Setup, real::MolecularReal, MolecularIntegrals};
use mandacaru_math::{fft::Poisson, linalg::real_eigen, Result};
use mandacaru_models::noncollinear;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

type CVector<R> = DVector<Complex<R>>;
type CMatrix<R> = DMatrix<Complex<R>>;

/// The symmetric part of `m`, in the calculation's scalar.
fn lifted_sym<R: MolecularReal>(m: &DMatrix<R>) -> DMatrix<R> {
    (m + m.transpose()) * R::constant(0.5)
}

fn lifted_complex<R: MolecularReal>(m: &DMatrix<R>) -> CMatrix<R> {
    m.map(|v| Complex::new(v, R::ZERO))
}

impl Setup {
    /// The explicit position derivative of the coupled screened exchange `E` (module
    /// documentation; `omega`, `fraction`) of the complex orbitals whose real and imaginary parts
    /// are the pseudo-orbitals `2 k` and `2 k + 1` of `pseudo` (unit weights), with grid values
    /// `psi` (`pseudo.len() x n`) and the real symmetric `couplings` (`count x count`). The two
    /// grid actions (`fraction` included) are for the caller's contraction with the basis
    /// derivative. The orbitals, the couplings and the force are in the scalar `R` of the
    /// integrals; the setup's tables (the one-center tensor, the compensation blocks) are float64
    /// and round once where they meet the state.
    pub fn coupled_exchange<R: MolecularReal>(
        &self,
        integrals: &MolecularIntegrals<R>,
        omega: f64,
        fraction: f64,
        pseudo: &[Occupied<R>],
        psi: &[R],
        couplings: &DMatrix<R>,
    ) -> Result<SpinorExchange<R>> {
        let ctx = &integrals.context;
        let exact_fraction = fraction;
        let fraction = R::constant(fraction);
        let (n, dv) = (
            integrals.grid.index.points(),
            R::constant(integrals.grid.index.dv()),
        );
        let count = pseudo.len() / 2;
        let size = |x: &DMatrix<R>| x.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
        if pseudo.len() % 2 != 0
            || psi.len() != pseudo.len() * n
            || couplings.shape() != (count, count)
            || size(&(couplings - couplings.transpose()))
                > R::constant(1e-12) * size(couplings).larger(R::ONE)
        {
            return Err(invalid(
                "coupled exchange needs pairs of pseudo-orbitals on the grid and symmetric couplings",
            ));
        }
        let c = |i: usize, j: usize| couplings[(i, j)];
        let zero = Complex::new(R::ZERO, R::ZERO);
        let wave = |i: usize, k: usize| Complex::new(psi[2 * i * n + k], psi[(2 * i + 1) * n + k]);
        let _memory = ctx.reserve(mandacaru_math::product(&[
            3 * count.max(1),
            n,
            std::mem::size_of::<Complex<R>>(),
        ])?)?;
        let scatter = |action: &[Complex<R>], out: &mut [R]| {
            for i in 0..count {
                for k in 0..n {
                    let value = action[i * n + k] * fraction;
                    out[2 * i * n + k] = value.re;
                    out[(2 * i + 1) * n + k] = value.im;
                }
            }
        };

        // The grid pairs under the screened kernel: one solve per coupled unordered pair.
        let mut grid = ctx.allocate::<R>(mandacaru_math::product(&[pseudo.len().max(1), n])?)?;
        {
            let mut action = vec![zero; count * n];
            let mut poisson = Poisson::<R>::screened(ctx, &integrals.grid, omega)?;
            let mut source = ctx.allocate::<Complex<R>>(n)?;
            let mut solved = ctx.allocate::<Complex<R>>(n)?;
            for i in 0..count {
                for j in 0..=i {
                    let w = c(i, j);
                    if w == R::ZERO {
                        continue;
                    }
                    for k in 0..n {
                        source.as_mut_slice()[k] = wave(j, k).conj() * wave(i, k);
                    }
                    poisson.solve_into(source.as_slice(), solved.as_mut_slice())?;
                    for k in 0..n {
                        let v = solved.as_slice()[k] * w;
                        action[i * n + k] -= wave(j, k) * v;
                        if i != j {
                            action[j * n + k] -= wave(i, k) * v.conj();
                        }
                    }
                }
            }
            scatter(&action, grid.as_mut_slice());
        }

        let atoms = self.screened_atoms::<R>(ctx, omega, exact_fraction)?;
        let channels = compensation::screened_channels(self, integrals, omega)?;
        let nch = channels.len();
        let (_, projected) = projections::project(self, integrals, pseudo)?;
        let x: Vec<Vec<CVector<R>>> = projected
            .iter()
            .map(|rows| {
                (0..count)
                    .map(|i| rows[2 * i].zip_map(&rows[2 * i + 1], Complex::new))
                    .collect()
            })
            .collect();
        // The screened Coulomb coupling of two multipoles (the moments' own build).
        let mut nothing = ctx.allocate::<R>(n)?;
        nothing.as_mut_slice().fill(R::ZERO);
        let moments = compensation::moments(
            self,
            integrals,
            &channels,
            None,
            (pseudo, &projected),
            (psi, nothing.as_slice(), false),
        )?;
        let usym = &moments.usym;
        let pair = |a: usize, i: usize, j: usize| (a * count + i) * count + j;
        let blocks: Vec<CMatrix<R>> = channels
            .iter()
            .map(|c| lifted_complex(&lifted_sym(&c.lifted)))
            .collect();
        let mut q = vec![zero; nch * count * count];
        let mut xw = vec![zero; nch * count * count];
        // `-sum_ij c_ij Re(Q^A_ji conj(phi_i) phi_j)`, the weight of the compensation centers' field.
        let mut center = vec![R::ZERO; nch * n];
        let mut compensation_action = vec![zero; count * n];
        let mut field = ctx.allocate::<R>(n)?;
        let mut t = vec![zero; count * n];
        for (a, channel) in channels.iter().enumerate() {
            let xa = &x[channel.atom];
            for i in 0..count {
                for j in 0..count {
                    q[pair(a, i, j)] = xa[i].dotc(&(&blocks[a] * &xa[j]));
                }
            }
            compensation::grid_field(integrals, channel, field.as_mut_slice());
            let f = field.as_slice();
            for i in 0..count {
                for j in 0..count {
                    if c(i, j) == R::ZERO {
                        continue;
                    }
                    let mut value = zero;
                    for k in 0..n {
                        value += wave(i, k).conj() * wave(j, k) * f[k];
                    }
                    xw[pair(a, i, j)] = value * dv;
                }
            }
            // t_i(k) = sum_j c_ij Q^A_ji phi_j(k).
            t.fill(zero);
            for i in 0..count {
                for j in 0..count {
                    let element = q[pair(a, j, i)] * c(i, j);
                    if element == zero {
                        continue;
                    }
                    for k in 0..n {
                        t[i * n + k] += element * wave(j, k);
                    }
                }
            }
            for i in 0..count {
                for k in 0..n {
                    let value = t[i * n + k];
                    compensation_action[i * n + k] -= value * f[k];
                    center[a * n + k] -= (wave(i, k).conj() * value).re;
                }
            }
        }
        drop(t);
        let mut compensation =
            ctx.allocate::<R>(mandacaru_math::product(&[pseudo.len().max(1), n])?)?;
        scatter(&compensation_action, compensation.as_mut_slice());
        drop(compensation_action);

        let samples = projections::derivative_samples(self, integrals)?;
        let force = |pi: Vec<Vec<CVector<R>>>| -> Vec<R> {
            let real: Vec<Vec<DVector<R>>> = pi
                .iter()
                .map(|rows| {
                    let mut out = vec![DVector::zeros(0); 2 * count];
                    for (i, row) in rows.iter().enumerate() {
                        out[2 * i] = row.map(|v| v.re);
                        out[2 * i + 1] = row.map(|v| v.im);
                    }
                    out
                })
                .collect();
            projections::force(integrals, pseudo, &samples, &real)
                .into_iter()
                .map(|v| v * fraction)
                .collect()
        };
        let mut contributions = Vec::new();

        // The pair integrals' exchange form in the projections: compensation-compensation,
        // grid-compensation and the one-center tensor.
        let mut pairs = Vec::new();
        for (atom, &species) in self.atoms.iter().enumerate() {
            let own: Vec<usize> = (0..nch).filter(|&a| channels[a].atom == atom).collect();
            let factors: Vec<CMatrix<R>> = atoms[species]
                .factors
                .iter()
                .map(|f| lifted_complex(&f.map(R::constant)))
                .collect();
            let weights = &atoms[species].weights;
            let xa = &x[atom];
            let p = xa.first().map_or(0, |v| v.len());
            let mut rows = Vec::with_capacity(count);
            for o in 0..count {
                let mut pi = CVector::zeros(p);
                for j in 0..count {
                    let coupling = Complex::new(c(j, o), R::ZERO);
                    if coupling.re == R::ZERO {
                        continue;
                    }
                    for &a in &own {
                        let coefficient = (0..nch)
                            .map(|b| q[pair(b, j, o)] * usym[(a, b)])
                            .sum::<Complex<R>>()
                            + xw[pair(a, j, o)];
                        pi += &blocks[a] * &xa[j] * (coefficient * coupling);
                    }
                    for (factor, &w) in factors.iter().zip(weights) {
                        let w = R::constant(w);
                        let element = xa[j].dotc(&(factor * &xa[o]));
                        pi += factor * &xa[j] * (element * w * coupling);
                    }
                }
                rows.push(pi * Complex::new(R::constant(-2.), R::ZERO));
            }
            pairs.push(rows);
        }
        contributions.push(Contribution {
            name: "hybrid_pairs/projection",
            gradient: force(pairs),
        });

        let mut exchange = DMatrix::<R>::zeros(nch, nch);
        for a in 0..nch {
            for b in 0..nch {
                let mut sum = R::ZERO;
                for i in 0..count {
                    for j in 0..count {
                        let w = c(i, j);
                        if w != R::ZERO {
                            sum += w * (q[pair(a, i, j)] * q[pair(b, j, i)]).re;
                        }
                    }
                }
                exchange[(a, b)] = R::constant(-0.5) * sum;
            }
        }
        let electrostatic =
            compensation::electrostatic_force(self, integrals, &channels, &exchange)?;
        contributions.push(Contribution {
            name: "hybrid_pairs/electrostatic",
            gradient: electrostatic.into_iter().map(|v| v * fraction).collect(),
        });
        let centers = compensation::field_force(integrals, &channels, |a, k| center[a * n + k])?;
        contributions.push(Contribution {
            name: "hybrid_pairs/compensation_center",
            gradient: centers.into_iter().map(|v| v * fraction).collect(),
        });
        Ok(SpinorExchange {
            grid,
            compensation,
            contributions,
        })
    }

    /// [`Self::hybrid_sphere_derivative`] for a spinor excited state: the reference `d0`, the
    /// relaxed difference `p` and the transition densities `t` are `2m x 2m` matrices of the
    /// orthonormal frame, and the polarization is the noncollinear functional of the four Pauli
    /// channels, so that a spin-flip or noncollinear direction is differentiated like any other:
    ///
    /// ```text
    /// -a sum_atoms [ tr(V dn_0[P]) + tr(O0 dn[P]) + tr(O1[P] dn[D0])
    ///                + 1/2 sum_j ( tr(O2[T_j, T_j] dn[D0]) + tr(O1[T_j] dn[T_j]) ) ],
    /// ```
    ///
    /// `O2[T, T]` being the second derivative of the operators along `T` over two (their `t^2`
    /// coefficient doubled by the two equal terms of a second difference). Three per atom.
    pub fn hybrid_sphere_spinor_derivative<R: crate::real::MolecularReal>(
        &self,
        integrals: &MolecularIntegrals<R>,
        omega: f64,
        fraction: f64,
        d0: &CMatrix<R>,
        p: &CMatrix<R>,
        t: &[CMatrix<R>],
    ) -> Result<Vec<R>> {
        let ctx = &integrals.context;
        let m = integrals.m();
        if [d0, p]
            .into_iter()
            .chain(t)
            .any(|x| x.shape() != (2 * m, 2 * m))
        {
            return Err(invalid("the sphere directions must match the spinor basis"));
        }
        let atoms = self.screened_atoms::<R>(ctx, omega, fraction)?;
        // The raw-AO form of each matrix: every spin block taken through `L X L^T`.
        let l = lifted_complex(&integrals.lowdin);
        let ao = |x: &CMatrix<R>| {
            let mut out = CMatrix::<R>::zeros(2 * m, 2 * m);
            for (row, column) in [(0, 0), (0, m), (m, 0), (m, m)] {
                let block = x.view((row, column), (m, m)).into_owned();
                out.view_mut((row, column), (m, m))
                    .copy_from(&(&l * block * l.transpose()));
            }
            out
        };
        let matrices: Vec<CMatrix<R>> = [d0, p].into_iter().chain(t).map(ao).collect();
        let (raw, _) = projections::project::<R>(self, integrals, &[])?;
        // `operators[matrix][atom][channel]`, the operators each matrix is contracted with.
        let mut operators: Vec<Vec<[DMatrix<R>; 4]>> = vec![Vec::new(); matrices.len()];
        for (a, &species) in self.atoms.iter().enumerate() {
            let c = raw[a].map(R::constant);
            let size = c.ncols();
            let components: Vec<[DMatrix<R>; 4]> = matrices
                .iter()
                .map(|x| {
                    std::array::from_fn(|k| {
                        let part = noncollinear::component(x, m, k).map(|z| z.re);
                        c.transpose() * part * &c
                    })
                })
                .collect();
            let polarization = &atoms[species].polarization;
            let ground = &components[0];
            let kernel = R::polarization_vector_kernel(polarization, ctx, ground)?;
            let first = R::polarization_vector(polarization, ctx, ground)?.operators;
            let along_p =
                R::polarization_vector_linear_response(polarization, ctx, &kernel, &components[1])?;
            let v = lifted_sym(&atoms[species].v.map(R::constant));
            let mut at_p: [DMatrix<R>; 4] = std::array::from_fn(|k| lifted_sym(&first[k]));
            at_p[0] += v;
            let mut at_d0: [DMatrix<R>; 4] = std::array::from_fn(|k| lifted_sym(&along_p[k]));
            let half = R::constant(0.5);
            for (j, change) in components[2..].iter().enumerate() {
                let along_t =
                    R::polarization_vector_linear_response(polarization, ctx, &kernel, change)?;
                let second =
                    R::polarization_vector_second_change(polarization, ctx, ground, change)?;
                for k in 0..4 {
                    at_d0[k] += lifted_sym(&second[k]) * half;
                }
                operators[2 + j].push(std::array::from_fn(|k| lifted_sym(&along_t[k]) * half));
            }
            debug_assert_eq!(at_p[0].ncols(), size);
            operators[0].push(at_d0);
            operators[1].push(at_p);
        }
        let mut total = vec![R::ZERO; 3 * integrals.geometry.numbers().len()];
        for (matrix, ops) in matrices.iter().zip(&operators) {
            let force = super::sphere_spinor_operator_force(self, integrals, matrix, ops)?;
            for (dst, &src) in total.iter_mut().zip(&force) {
                *dst += R::constant(-fraction) * src;
            }
        }
        Ok(total)
    }

    /// The explicit derivative of `-fraction` times the spheres' frozen short-range semilocal
    /// exchange `tr(V n)` and its polarization `P(n_up, n_dn)` (`omega`) along an excited
    /// state's directions, at fixed raw-AO spin matrices: the reference `d0`, the relaxed
    /// difference `p` (first derivative) and the transition density `t` (second derivative),
    ///
    /// ```text
    /// -a sum_atoms,s [ tr(V dn_s[P]) + tr(O0_s dn_s[P]) + tr((O1_s[P] + O2_s[T, T]) dn_s[D0])
    ///                  + 2 tr(O1_s[T] dn_s[T]) ],
    /// ```
    ///
    /// with `O0 = dP/dn_s` at the reference, `O1` its first change, `O2` its second derivative
    /// along `T` (projector layout) and `dn_s[M]` the position derivative of the projections of
    /// `M` at fixed `M`. Three per atom.
    ///
    /// The directions, the pseudo-orbitals and the force are in the scalar `R` of `integrals`;
    /// the spheres' polarization functional (its occupations, kernel and changes) is evaluated in
    /// that scalar too.
    pub fn hybrid_sphere_derivative<R: crate::real::MolecularReal>(
        &self,
        integrals: &MolecularIntegrals<R>,
        omega: f64,
        fraction: f64,
        d0: [&DMatrix<R>; 2],
        p: [&DMatrix<R>; 2],
        t: [&DMatrix<R>; 2],
    ) -> Result<Vec<R>> {
        let ctx = &integrals.context;
        let m = integrals.m();
        if [d0, p, t].iter().flatten().any(|x| x.shape() != (m, m)) {
            return Err(invalid("the sphere directions must match the basis"));
        }
        let atoms = self.screened_atoms::<R>(ctx, omega, fraction)?;
        // Pseudo-orbitals of each matrix and spin (signed weights), tagged by their matrix.
        let mut orbitals = Vec::new();
        let mut role = Vec::new();
        // The eigenvalues below the matrix's rounding are noise.
        let floor = R::constant(1e-14).larger(R::EPS);
        for (r, matrix) in [d0, p, t].iter().enumerate() {
            for (spin, x) in matrix.iter().enumerate() {
                let (values, vectors) = real_eigen((*x + x.transpose()) * R::constant(0.5))?;
                let largest = values.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
                for (j, &value) in values.iter().enumerate() {
                    if value.mag() <= floor * largest {
                        continue;
                    }
                    orbitals.push(Occupied {
                        spin,
                        weight: value,
                        energy: R::ZERO,
                        w_weight: R::ZERO,
                        ao: vectors.column(j).iter().copied().collect(),
                    });
                    role.push(r);
                }
            }
        }
        let (_, projected) = projections::project(self, integrals, &orbitals)?;
        let mut pi: Vec<Vec<DVector<R>>> = Vec::new();
        for (a, &species) in self.atoms.iter().enumerate() {
            let size = self.species_terms[species].projectors.len();
            // `n[matrix][spin]` in the projector layout.
            let mut n = [[(); 2]; 3].map(|row| row.map(|_| DMatrix::<R>::zeros(size, size)));
            for (o, orbital) in orbitals.iter().enumerate() {
                let x = &projected[a][o];
                n[role[o]][orbital.spin] += x * x.transpose() * orbital.weight;
            }
            let polarization = &atoms[species].polarization;
            let ground = R::polarization(polarization, ctx, &n[0][0], &n[0][1])?;
            let kernel = R::polarization_kernel(polarization, ctx, &n[0][0], &n[0][1])?;
            let along_p =
                R::polarization_linear_response(polarization, &kernel, &n[1][0], &n[1][1])?;
            let along_t =
                R::polarization_linear_response(polarization, &kernel, &n[2][0], &n[2][1])?;
            let second = R::polarization_second_change(
                polarization,
                &n[0][0],
                &n[0][1],
                &n[2][0],
                &n[2][1],
            )?;
            let v = lifted_sym(&atoms[species].v.map(R::constant));
            let ground = [&ground.up, &ground.down];
            let two = R::constant(2.);
            let operator = |r: usize, s: usize| match r {
                0 => lifted_sym(&(&along_p[s] + &second[s] * two)),
                1 => &v + lifted_sym(ground[s]),
                _ => lifted_sym(&along_t[s]) * two,
            };
            let operators = [0, 1, 2].map(|r| [0, 1].map(|s| operator(r, s)));
            let scale = R::constant(-2.);
            pi.push(
                orbitals
                    .iter()
                    .enumerate()
                    .map(|(o, orbital)| {
                        &operators[role[o]][orbital.spin]
                            * &projected[a][o]
                            * (scale * orbital.weight * R::constant(fraction))
                    })
                    .collect(),
            );
        }
        let samples = projections::derivative_samples(self, integrals)?;
        Ok(projections::force(integrals, &orbitals, &samples, &pi))
    }
}
