//! The screened exact exchange of a spinor state in the gradient.
//!
//! A spinor state of unit occupations, `D = sum_i psi_i psi_i^+` with two-component spinors
//! `psi_i = (psi_i,up, psi_i,dn)`, has the exchange form of the scalar hybrid
//! ([`super::screened`]) with every pair quantity summed over the two components:
//!
//! ```text
//! E_x = -(a/2) sum_ij (rho_ij | rho_ji),   rho_ij = sum_s conj(psi_is) psi_js + sum_A Q^A_ij g_A,
//! Q^A_ij = sum_s x_is^+ B_A x_js,          X_k,ij = sum_s x_is^+ F_k x_js
//! ```
//!
//! (`x_is` the projections of component `s`, `B_A` the compensation blocks, `F_k` and `w_k` the
//! screened one-center tensor), plus the frozen short-range semilocal exchange of the spheres and
//! its non-collinear polarization `P(Re Q^0..3)` (`screened_polarization::vector`). For a real
//! spinor with one component every term here is the scalar term of that spin.
//!
//! The derivatives are taken with respect to `conj(x_is)` and `conj(psi_is)`: `pi_is = 2 dE /
//! d conj(x_is)` and the grid action `A_is = dE / d conj(psi_is)` (the exchange operator on the
//! component). Since `dE = Re sum (pi^+ dx) = sum [Re pi . d Re x + Im pi . d Im x]`, the caller
//! carries each spinor as four real pseudo-orbitals `(i, s, Re)`, `(i, s, Im)` of unit weight, and
//! the real contractions (`projections::force`, the grid contraction of the basis derivative)
//! apply unchanged.
use super::{compensation, projections, Contribution, Occupied};
use crate::{paw::invalid, paw::Setup, real::MolecularReal, MolecularIntegrals};
use mandacaru_math::{fft::Poisson, Buffer, Result};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

type CVector<R> = DVector<Complex<R>>;
type CMatrix<R> = DMatrix<Complex<R>>;

/// The index of pseudo-orbital `(spinor, component, part)`, `part` 0 the real and 1 the
/// imaginary part.
pub fn pseudo_index(spinor: usize, component: usize, part: usize) -> usize {
    (2 * spinor + component) * 2 + part
}

/// What [`Setup::spinor_hybrid`] returns: the two grid actions on the pseudo-orbitals (`fraction`
/// included), for the caller's contraction with the basis derivative, and every other part.
pub struct SpinorExchange<R = f64> {
    /// The grid pairs' exchange action, `-a sum_j psi_js v_ji` (Re and Im per component).
    pub grid: Buffer<R>,
    /// The compensation charges' part, `-a sum_j psi_js sum_A Q^A_ji g_A`.
    pub compensation: Buffer<R>,
    pub contributions: Vec<Contribution<R>>,
}

fn sym<R: MolecularReal>(m: &DMatrix<R>) -> DMatrix<R> {
    (m + m.transpose()) * R::constant(0.5)
}

fn complex<R: MolecularReal>(m: &DMatrix<R>) -> CMatrix<R> {
    m.map(|v| Complex::new(v, R::ZERO))
}

/// A float64 table of the setup (a tensor, a weight, a potential) as the calculation's scalar
/// reads it, rounded once.
fn table<R: MolecularReal>(m: &DMatrix<f64>) -> DMatrix<R> {
    m.map(R::constant)
}

impl Setup {
    /// The explicit position derivative of the screened exchange (`omega`, `fraction`) of the
    /// spinor state whose pseudo-orbitals are `pseudo` (layout [`pseudo_index`], unit weights)
    /// with grid values `psi` (`pseudo.len() x n`), in the scalar of the integrals. The setup's
    /// tables (the one-center tensors, the compensation blocks, the electrostatic matrices) are
    /// float64 and round once where they meet the state.
    ///
    /// `omega = 0` is the full-range limit, the exact exchange of Hartree-Fock: the bare Coulomb
    /// kernel on the grid, the bare compensation channels (with the calculation's cached
    /// electrostatics) and the bare one-center tensor of the species. The frozen short-range
    /// semilocal exchange and its polarization belong to a hybrid and are absent there; the
    /// frozen-core exchange of the Hartree-Fock model is linear in the density and stays with
    /// the charge channel's contraction. The terms carry the names of the collinear
    /// Hartree-Fock exchange (`exchange/basis`, `pairs_exchange/*`).
    pub fn spinor_hybrid<R: MolecularReal>(
        &self,
        integrals: &MolecularIntegrals<R>,
        omega: f64,
        fraction: f64,
        pseudo: &[Occupied<R>],
        psi: &[R],
    ) -> Result<SpinorExchange<R>> {
        self.spinor_hybrid_coupled(integrals, omega, fraction, pseudo, psi, None)
    }

    /// [`Self::spinor_hybrid`] with optional real symmetric pair couplings `couplings`
    /// (`count x count`, `count = pseudo.len() / 4`): `-(fraction/2) sum_ij c_ij (rho_ij | rho_ji)`.
    pub fn spinor_coupled_exchange<R: MolecularReal>(
        &self,
        integrals: &MolecularIntegrals<R>,
        omega: f64,
        fraction: f64,
        pseudo: &[Occupied<R>],
        psi: &[R],
        couplings: &DMatrix<R>,
    ) -> Result<SpinorExchange<R>> {
        self.spinor_hybrid_coupled(integrals, omega, fraction, pseudo, psi, Some(couplings))
    }

    fn spinor_hybrid_coupled<R: MolecularReal>(
        &self,
        integrals: &MolecularIntegrals<R>,
        omega: f64,
        fraction: f64,
        pseudo: &[Occupied<R>],
        psi: &[R],
        couplings: Option<&DMatrix<R>>,
    ) -> Result<SpinorExchange<R>> {
        let ctx = &integrals.context;
        let exact_fraction = fraction;
        let fraction = R::constant(fraction);
        let (n, dv) = (
            integrals.grid.index.points(),
            R::constant(integrals.grid.index.dv()),
        );
        if pseudo.len() % 4 != 0 || psi.len() != pseudo.len() * n {
            return Err(invalid(
                "spinor pseudo-orbitals come in fours, each sampled on the grid",
            ));
        }
        let count = pseudo.len() / 4;
        if let Some(c) = couplings {
            let size = |x: &DMatrix<R>| x.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
            if c.shape() != (count, count)
                || size(&(c - c.transpose())) > R::constant(1e-12) * size(c).larger(R::ONE)
            {
                return Err(invalid(
                    "coupled spinor exchange needs symmetric couplings matching the spinor count",
                ));
            }
        }
        let coupling = |i: usize, j: usize| couplings.map_or(R::ONE, |c| c[(i, j)]);
        let e = pseudo_index;
        let zero = Complex::new(R::ZERO, R::ZERO);
        let wave = |i: usize, s: usize, k: usize| {
            Complex::new(psi[e(i, s, 0) * n + k], psi[e(i, s, 1) * n + k])
        };
        let _memory = ctx.reserve(mandacaru_math::product(&[
            2 * count.max(1),
            n,
            std::mem::size_of::<Complex<R>>(),
            3,
        ])?)?;

        // The grid pairs under the screened kernel: one solve per unordered pair.
        let mut grid = ctx.allocate::<R>(mandacaru_math::product(&[pseudo.len().max(1), n])?)?;
        {
            let mut action = vec![zero; 2 * count * n];
            let mut poisson = Poisson::<R>::screened(ctx, &integrals.grid, omega)?;
            let mut source = ctx.allocate::<Complex<R>>(n)?;
            let mut solved = ctx.allocate::<Complex<R>>(n)?;
            for i in 0..count {
                for j in 0..=i {
                    let w = coupling(i, j);
                    if w == R::ZERO {
                        continue;
                    }
                    for k in 0..n {
                        source.as_mut_slice()[k] =
                            (0..2).map(|s| wave(j, s, k).conj() * wave(i, s, k)).sum();
                    }
                    poisson.solve_into(source.as_slice(), solved.as_mut_slice())?;
                    for s in 0..2 {
                        for k in 0..n {
                            let v = solved.as_slice()[k] * w;
                            action[(2 * i + s) * n + k] -= wave(j, s, k) * v;
                            if i != j {
                                action[(2 * j + s) * n + k] -= wave(i, s, k) * v.conj();
                            }
                        }
                    }
                }
            }
            scatter(&action, count, n, fraction, grid.as_mut_slice());
        }

        let full_range = omega == 0.;
        let atoms = (!full_range)
            .then(|| self.screened_atoms::<R>(ctx, omega, exact_fraction))
            .transpose()?;
        // The one-center factors and weights of a species: the screened tensor or the bare one.
        let one_center = |species: usize| -> (&[DMatrix<f64>], &[f64]) {
            match &atoms {
                Some(atoms) => (&atoms[species].factors, &atoms[species].weights),
                None => (
                    &self.species_terms[species].factors,
                    &self.species_terms[species].weights,
                ),
            }
        };
        let channels = if full_range {
            compensation::channels(self)
        } else {
            compensation::screened_channels(self, integrals, omega)?
        };
        let nch = channels.len();
        let (_, projected) = projections::project(self, integrals, pseudo)?;
        let x: Vec<Vec<[CVector<R>; 2]>> = projected
            .iter()
            .map(|rows| {
                (0..count)
                    .map(|i| {
                        std::array::from_fn(|s| {
                            rows[e(i, s, 0)].zip_map(&rows[e(i, s, 1)], Complex::new)
                        })
                    })
                    .collect()
            })
            .collect();
        // The screened Coulomb coupling of two multipoles (the moments' own build).
        let mut nothing = ctx.allocate::<R>(n)?;
        nothing.as_mut_slice().fill(R::ZERO);
        // The bare channels match the calculation's cached electrostatic matrices; a screened
        // coupling is evaluated.
        let cached = integrals
            .corrections
            .as_ref()
            .and_then(|c| Some((c.electrostatic.as_ref()?, c.ionic.as_deref()?)))
            .filter(|_| full_range);
        let moments = compensation::moments(
            self,
            integrals,
            &channels,
            cached,
            (pseudo, &projected),
            (psi, nothing.as_slice(), false),
        )?;
        let usym = &moments.usym;
        let pair = |a: usize, i: usize, j: usize| (a * count + i) * count + j;
        let blocks: Vec<CMatrix<R>> = channels.iter().map(|c| complex(&sym(&c.lifted))).collect();
        let mut q = vec![zero; nch * count * count];
        let mut xw = vec![zero; nch * count * count];
        // `-sum_ij Re(Q^A_ji rho_ij(k))`, the weight of the compensation centers' field.
        let mut center = vec![R::ZERO; nch * n];
        let mut compensation_action = vec![zero; 2 * count * n];
        let mut field = ctx.allocate::<R>(n)?;
        let mut t = vec![zero; 2 * count * n];
        for (a, channel) in channels.iter().enumerate() {
            let xa = &x[channel.atom];
            for i in 0..count {
                for j in 0..count {
                    q[pair(a, i, j)] = (0..2)
                        .map(|s| xa[i][s].dotc(&(&blocks[a] * &xa[j][s])))
                        .sum();
                }
            }
            compensation::grid_field(integrals, channel, field.as_mut_slice());
            let f = field.as_slice();
            for i in 0..count {
                for j in 0..count {
                    let mut value = zero;
                    for k in 0..n {
                        value += (wave(i, 0, k).conj() * wave(j, 0, k)
                            + wave(i, 1, k).conj() * wave(j, 1, k))
                            * f[k];
                    }
                    xw[pair(a, i, j)] = value * dv;
                }
            }
            // t_is(k) = sum_j c_ij Q^A_ji psi_js(k).
            t.fill(zero);
            for i in 0..count {
                for j in 0..count {
                    let w = coupling(i, j);
                    if w == R::ZERO {
                        continue;
                    }
                    let element = q[pair(a, j, i)] * w;
                    if element == zero {
                        continue;
                    }
                    for s in 0..2 {
                        for k in 0..n {
                            t[(2 * i + s) * n + k] += element * wave(j, s, k);
                        }
                    }
                }
            }
            for i in 0..count {
                for s in 0..2 {
                    for k in 0..n {
                        let value = t[(2 * i + s) * n + k];
                        compensation_action[(2 * i + s) * n + k] -= value * f[k];
                        center[a * n + k] -= (wave(i, s, k).conj() * value).re;
                    }
                }
            }
        }
        drop(t);
        let mut compensation =
            ctx.allocate::<R>(mandacaru_math::product(&[pseudo.len().max(1), n])?)?;
        scatter(
            &compensation_action,
            count,
            n,
            fraction,
            compensation.as_mut_slice(),
        );
        drop(compensation_action);

        let samples = projections::derivative_samples(self, integrals)?;
        let minus_two = Complex::new(R::constant(-2.), R::ZERO);
        let force = |pi: Vec<Vec<[CVector<R>; 2]>>| -> Vec<R> {
            let real: Vec<Vec<DVector<R>>> = pi
                .iter()
                .map(|rows| {
                    let mut out = vec![DVector::zeros(0); 4 * count];
                    for (i, row) in rows.iter().enumerate() {
                        for s in 0..2 {
                            out[e(i, s, 0)] = row[s].map(|v| v.re);
                            out[e(i, s, 1)] = row[s].map(|v| v.im);
                        }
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
        let name =
            |hybrid: &'static str, exact: &'static str| if full_range { exact } else { hybrid };

        // The pair integrals' exchange form in the projections: compensation-compensation,
        // grid-compensation and the one-center tensor.
        let mut pairs = Vec::new();
        for (atom, &species) in self.atoms.iter().enumerate() {
            let own: Vec<usize> = (0..nch).filter(|&a| channels[a].atom == atom).collect();
            let (factors, weights) = one_center(species);
            let factors: Vec<CMatrix<R>> = factors.iter().map(|f| complex(&table(f))).collect();
            let xa = &x[atom];
            let p = xa.first().map_or(0, |v| v[0].len());
            let mut rows = Vec::with_capacity(count);
            for o in 0..count {
                let mut pi: [CVector<R>; 2] = std::array::from_fn(|_| CVector::zeros(p));
                for j in 0..count {
                    let w_oj = coupling(o, j);
                    if w_oj == R::ZERO {
                        continue;
                    }
                    for &a in &own {
                        let coefficient = ((0..nch)
                            .map(|b| q[pair(b, j, o)] * usym[(a, b)])
                            .sum::<Complex<R>>()
                            + xw[pair(a, j, o)])
                            * w_oj;
                        for s in 0..2 {
                            pi[s] += &blocks[a] * &xa[j][s] * coefficient;
                        }
                    }
                    for (factor, &w) in factors.iter().zip(weights) {
                        let w = R::constant(w);
                        let element: Complex<R> =
                            (0..2).map(|s| xa[j][s].dotc(&(factor * &xa[o][s]))).sum();
                        for s in 0..2 {
                            pi[s] += factor * &xa[j][s] * (element * w * w_oj);
                        }
                    }
                }
                rows.push(pi.map(|v| v * minus_two));
            }
            pairs.push(rows);
        }
        contributions.push(Contribution {
            name: name("hybrid_pairs/projection", "pairs_exchange/projection"),
            gradient: force(pairs),
        });

        let mut exchange = DMatrix::<R>::zeros(nch, nch);
        for a in 0..nch {
            for b in 0..nch {
                let mut sum = R::ZERO;
                for i in 0..count {
                    for j in 0..count {
                        let w = coupling(i, j);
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
            name: name("hybrid_pairs/electrostatic", "pairs_exchange/electrostatic"),
            gradient: electrostatic.into_iter().map(|v| v * fraction).collect(),
        });
        let centers = compensation::field_force(integrals, &channels, |a, k| center[a * n + k])?;
        contributions.push(Contribution {
            name: name(
                "hybrid_pairs/compensation_center",
                "pairs_exchange/compensation_center",
            ),
            gradient: centers.into_iter().map(|v| v * fraction).collect(),
        });
        let Some(atoms) = atoms.filter(|_| couplings.is_none()) else {
            return Ok(SpinorExchange {
                grid,
                compensation,
                contributions,
            });
        };

        // The frozen short-range semilocal exchange of the spheres, linear in their density.
        let one_body = self
            .atoms
            .iter()
            .enumerate()
            .map(|(atom, &species)| {
                let v = complex(&sym(&table::<R>(&atoms[species].v)));
                x[atom]
                    .iter()
                    .map(|xi| std::array::from_fn(|s| &v * &xi[s] * minus_two))
                    .collect()
            })
            .collect();
        contributions.push(Contribution {
            name: "hybrid_one_body/projection",
            gradient: force(one_body),
        });

        // Its non-collinear polarization: `O^a = dP/dQ^a` of the sphere's Pauli components,
        // lifted to the spin blocks `H_uu = O^0 + O^3`, `H_dd = O^0 - O^3`, `H_ud = O^1 - i O^2`,
        // `H_du = O^1 + i O^2`, and `pi_is = -2 sum_t H_st x_it`. The sphere's energy is the
        // noncollinear gradient functional of the grid on the radial fields of the sphere, a function
        // of the state through the Pauli components alone, so the explicit operator is the whole
        // term (no axis, no response through the grid's potentials). The functional is the
        // setup's float64 radial table: the Pauli components widen exactly into it and its
        // operators round once.
        let mut polarization = Vec::new();
        for (atom, &species) in self.atoms.iter().enumerate() {
            let xa = &x[atom];
            let p = xa.first().map_or(0, |v| v[0].len());
            let mut gamma: [[CMatrix<R>; 2]; 2] =
                std::array::from_fn(|_| std::array::from_fn(|_| CMatrix::<R>::zeros(p, p)));
            for xi in xa {
                for s in 0..2 {
                    for t in 0..2 {
                        gamma[s][t] += &xi[s] * xi[t].adjoint();
                    }
                }
            }
            let i = Complex::new(R::ZERO, R::ONE);
            let pauli: [DMatrix<R>; 4] = [
                (&gamma[0][0] + &gamma[1][1]).map(|v| v.re),
                (&gamma[0][1] + &gamma[1][0]).map(|v| v.re),
                ((&gamma[0][1] - &gamma[1][0]) * i).map(|v| v.re),
                (&gamma[0][0] - &gamma[1][1]).map(|v| v.re),
            ];
            let terms = <R as crate::sphere_terms::SphereScalar>::vector_gradient(
                &atoms[species].polarization,
                ctx,
                &pauli,
            )?;
            let [o0, o1, o2, o3] = terms.operators.map(|o| complex(&sym(&o)));
            let h = [[&o0 + &o3, &o1 - &o2 * i], [&o1 + &o2 * i, &o0 - &o3]];
            polarization.push(
                xa.iter()
                    .map(|xi| {
                        std::array::from_fn(|s| (&h[s][0] * &xi[0] + &h[s][1] * &xi[1]) * minus_two)
                    })
                    .collect(),
            );
        }
        contributions.push(Contribution {
            name: "hybrid_polarization/projection",
            gradient: force(polarization),
        });

        Ok(SpinorExchange {
            grid,
            compensation,
            contributions,
        })
    }
}

/// `fraction` times a complex component action (`[spinor][component][point]`) as the real
/// pseudo-orbital rows of [`pseudo_index`].
fn scatter<R: MolecularReal>(
    action: &[Complex<R>],
    count: usize,
    n: usize,
    fraction: R,
    out: &mut [R],
) {
    for i in 0..count {
        for s in 0..2 {
            for k in 0..n {
                let value = action[(2 * i + s) * n + k] * fraction;
                out[pseudo_index(i, s, 0) * n + k] = value.re;
                out[pseudo_index(i, s, 1) * n + k] = value.im;
            }
        }
    }
}
