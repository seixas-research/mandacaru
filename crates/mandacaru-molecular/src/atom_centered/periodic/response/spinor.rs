//! Linear response of a spinor (spin-orbit or noncollinear) crystal at `q = 0`: the Tamm-Dancoff
//! or Casida excitations between the two-component bands of the state `Solid::solve_spinor_state`
//! converged.
//!
//! The transitions are `(k, i -> a)` of the spinor bands (one electron per band). The pair
//! density of a transition is the four Pauli components `P_c = psi_i^+ sigma_c psi_a` (charge and
//! the three components of the magnetization), each with its gradient for a gradient functional.
//! The Hartree change is that of the charge component alone. The semilocal change is the exact
//! derivative of the noncollinear potential and fluxes of the SCF: the Jacobian of the sixteen
//! partials of the point function ([`mandacaru_models::noncollinear_gga`]) along the sixteen
//! fields, formed once per point from the point function's Hessians. The exact exchange of a
//! hybrid (the Gamma point) is the spin-summed pair-potential contraction `(ij|ab)`, `(aj|bi)`
//! with the screened or unscreened kernel the SCF used. The spin-orbit coupling enters through
//! the reference bands and levels only: the kernel is spin-orbit free.
//!
//! The matrices and their solution are those of the collinear response (`A`, `B` of
//! [`super`], the Hermitian problem of the Cholesky factor of `[[A, B], [B*, A*]]`). A time
//! reversed partner `-k` of a merged k-point has the pair components `s_c conj(P_c)` with
//! `s = (+, -, -, -)` (the charge is even, the magnetization odd), and its momentum element is
//! `-conj(p_ia)`. A Kramers pair of bands gives pairs of degenerate roots. The optical matrix
//! elements are those of the momentum `-i grad` (the velocity of the spin-orbit term is not
//! added).
use super::{cross_rect, hermitize, plane, solve, Kernel, Matrix, Request, Response, Root};
use crate::atom_centered::periodic::{bloch::Cx, solid::Solid, solid::SpinorState};
use crate::{invalid, real::MolecularReal};
use mandacaru_math::Result;
use mandacaru_models::grid_xc::GridReal;
use mandacaru_models::noncollinear_gga::{Fields, Semilocal};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;

struct Element {
    block: usize,
    i: usize,
    a: usize,
    flip: bool,
}

/// `x^+ sigma_c y` of two spinors `[up, down]`.
fn pauli<R: MolecularReal>(c: usize, x: [Complex<R>; 2], y: [Complex<R>; 2]) -> Complex<R> {
    let (xu, xd) = (x[0].conj(), x[1].conj());
    let i = Complex::new(R::ZERO, R::ONE);
    match c {
        0 => xu * y[0] + xd * y[1],
        1 => xu * y[1] + xd * y[0],
        2 => (xd * y[0] - xu * y[1]) * i,
        _ => xu * y[0] - xd * y[1],
    }
}

/// The sign time reversal gives the field `q` of the sixteen (`n`, `m_a`, `d_i n`, `d_i m_a`):
/// even for the charge, odd for the magnetization.
fn reversed(q: usize) -> bool {
    !(q == 0 || (4..7).contains(&q))
}

/// The Jacobian of the noncollinear semilocal partials at the ground state: `[g][q][q']`, the
/// derivative of partial `q` (potential or flux) along field `q'`.
struct Jacobian<R: GridReal> {
    jac: Vec<R>,
    live: Vec<bool>,
}

impl<R: MolecularReal> Jacobian<R> {
    fn new(
        functional: &str,
        gradient: bool,
        rho: &[Vec<R>],
        slope: &[[Vec<R>; 3]],
    ) -> Result<Self> {
        let nq = if gradient { 16 } else { 4 };
        let n = rho[0].len();
        let point = Semilocal::new(functional, false)?;
        let rows: Vec<Option<Vec<R>>> = (0..n)
            .into_par_iter()
            .map(|g| {
                if rho[0][g] <= R::WEIGHT_CUTOFF {
                    return Ok(None);
                }
                let mut fields = Fields {
                    n: rho[0][g],
                    m: [rho[1][g], rho[2][g], rho[3][g]],
                    grad_n: [R::ZERO; 3],
                    grad_m: [[R::ZERO; 3]; 3],
                };
                if gradient {
                    for i in 0..3 {
                        fields.grad_n[i] = slope[0][i][g];
                        for a in 0..3 {
                            fields.grad_m[i][a] = slope[a + 1][i][g];
                        }
                    }
                }
                let tape = R::noncollinear_record(&point, &fields)?;
                let mut row = vec![R::ZERO; nq * nq];
                for q2 in 0..nq {
                    let mut unit = [R::ZERO; 16];
                    unit[q2] = R::ONE;
                    let change = Fields::from_array(unit);
                    let out = R::noncollinear_slope(&point, &tape, &fields, &change)?;
                    let arr = out.to_array();
                    for q in 0..nq {
                        row[q * nq + q2] = arr[q];
                    }
                }
                Ok(Some(row))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut jac = vec![R::ZERO; n * nq * nq];
        let mut live = vec![false; n];
        for (g, row) in rows.into_iter().enumerate() {
            if let Some(row) = row {
                live[g] = true;
                jac[g * nq * nq..(g + 1) * nq * nq].copy_from_slice(&row);
            }
        }
        Ok(Self { jac, live })
    }
}

impl<R: MolecularReal> Solid<R> {
    /// The excitations of the converged spinor state at `q = 0`.
    pub fn response_spinor(
        &self,
        state: &SpinorState<R>,
        functional: &str,
        request: &Request,
    ) -> Result<Response> {
        let definition = mandacaru_models::functional(functional)?;
        let adiabatic = request.kernel == Kernel::Adiabatic;
        if definition.nonlocal_b.is_some() && adiabatic {
            return Err(invalid(
                "the response of a NAO-AE crystal does not carry the rVV10 nonlocal correlation kernel yet: use kernel='hartree' or a semilocal or hybrid functional",
            ));
        }
        if self.has_hubbard() && adiabatic {
            return Err(invalid(
                "the +U kernel of a spinor crystal's response is not built: use kernel='hartree' or a crystal without hubbard_u",
            ));
        }
        if definition.semilocal.meta() && adiabatic {
            return Err(invalid(
                "the adiabatic kernel of a spinor crystal is built for LDA and gradient functionals; a meta-GGA spinor crystal takes kernel='hartree'",
            ));
        }
        let nk = self.kpoints.len();
        let n = self.grid.len();
        let m = self.m();
        let m2 = 2 * m;
        let exact = state.exchange_fraction;
        let omega = state.exchange_omega;
        let hartree_on = request.kernel != Kernel::Independent;
        let exchange_on = adiabatic && exact > 0.;
        if exchange_on && (nk != 1 || self.kpoints[0].fraction.iter().any(|f| f.abs() > 1e-12)) {
            return Err(invalid(
                "the exact-exchange response of a crystal is built for the Gamma point: fold the mesh into a supercell",
            ));
        }
        if exchange_on && self.fit_active() {
            return Err(invalid(
                "the exact-exchange response is built for the exact pair integrals, not for a density fit",
            ));
        }
        let mut occupied = vec![];
        for b in 0..nk {
            let mut o = 0;
            for f in &state.occupations[b] {
                if *f > R::constant(0.5) {
                    o += 1;
                } else if *f > R::constant(1e-7) {
                    return Err(invalid(
                        "the response of a crystal needs whole occupied bands: a partly filled band (a metal, or a smearing width comparable to the gap) has no vertical transitions in this solver",
                    ));
                }
            }
            if o >= m2 || o == 0 {
                return Err(invalid(
                    "the crystal has no occupied or no empty bands to excite between",
                ));
            }
            occupied.push(o);
        }
        let total = request.mesh_points.max(1) as f64;
        let mut elements: Vec<Element> = vec![];
        for b in 0..nk {
            let doubled = (self.kpoints[b].weight * total - 2.).abs() < 1e-6;
            let o = occupied[b];
            let top = if request.bands == 0 {
                m2
            } else {
                (o + request.bands).min(m2)
            };
            for flip in [false, true] {
                if flip && !doubled {
                    continue;
                }
                for i in 0..o {
                    for a in o..top {
                        elements.push(Element {
                            block: b,
                            i,
                            a,
                            flip,
                        });
                    }
                }
            }
        }
        let nu = elements.len();
        let gradient_on = adiabatic && definition.semilocal.gradient();
        let semilocal_on = adiabatic;
        let nq = if gradient_on { 16 } else { 4 };
        let bytes = nu * n * nq * 2 * std::mem::size_of::<R>();
        if bytes > 3 << 30 {
            return Err(invalid(format!(
                "the response needs {} MB of pair densities ({} transitions on {} points): use fewer virtual bands (`bands`), a smaller cell or a coarser grid level",
                bytes >> 20,
                nu,
                n
            )));
        }
        let weight = &self.weight;
        let mut re: Vec<Vec<R>> = (0..nq).map(|_| vec![R::ZERO; nu * n]).collect();
        let mut im: Vec<Vec<R>> = (0..nq).map(|_| vec![R::ZERO; nu * n]).collect();
        let mut momentum: Vec<[Complex<R>; 3]> = vec![[Complex::new(R::ZERO, R::ZERO); 3]; nu];
        let mut by_block: Vec<Vec<usize>> = vec![vec![]; nk];
        for (e, el) in elements.iter().enumerate() {
            by_block[el.block].push(e);
        }
        let zero = Complex::new(R::ZERO, R::ZERO);
        for b in 0..nk {
            let bloch = self.bloch_k(b);
            let c = &state.coefficients[b];
            let up = DMatrix::from_fn(m, m2, |r, j| c[(r, j)]);
            let dn = DMatrix::from_fn(m, m2, |r, j| c[(m + r, j)]);
            let (ur, ui) = bloch.value.bands(&up);
            let (dr, di) = bloch.value.bands(&dn);
            let grads: Vec<[(DMatrix<R>, DMatrix<R>); 2]> = if gradient_on {
                (0..3)
                    .map(|a| [bloch.gradient[a].bands(&up), bloch.gradient[a].bands(&dn)])
                    .collect()
            } else {
                vec![]
            };
            let mom: Vec<Matrix<R>> = (0..3)
                .map(|a| {
                    let cross = Cx::cross(&bloch.value, &bloch.gradient[a], weight);
                    cross.map(|z| Complex::new(z.im, -z.re))
                })
                .collect();
            let spinor = |band: usize, g: usize| -> [Complex<R>; 2] {
                [
                    Complex::new(ur[(g, band)], ui[(g, band)]),
                    Complex::new(dr[(g, band)], di[(g, band)]),
                ]
            };
            let slope = |axis: usize, band: usize, g: usize| -> [Complex<R>; 2] {
                let (u, d) = (&grads[axis][0], &grads[axis][1]);
                [
                    Complex::new(u.0[(g, band)], u.1[(g, band)]),
                    Complex::new(d.0[(g, band)], d.1[(g, band)]),
                ]
            };
            for &e in &by_block[b] {
                let el = &elements[e];
                for g in 0..n {
                    let (xi, ya) = (spinor(el.i, g), spinor(el.a, g));
                    let mut store = |q: usize, z: Complex<R>| {
                        // The time-reversed partner carries `s conj(P)`.
                        let z = if el.flip {
                            let z = z.conj();
                            if reversed(q) {
                                -z
                            } else {
                                z
                            }
                        } else {
                            z
                        };
                        re[q][e + g * nu] = z.re;
                        im[q][e + g * nu] = z.im;
                    };
                    for cc in 0..4 {
                        store(cc, pauli(cc, xi, ya));
                    }
                    if gradient_on {
                        for axis in 0..3 {
                            let (gi, ga) = (slope(axis, el.i, g), slope(axis, el.a, g));
                            store(4 + axis, pauli(0, gi, ya) + pauli(0, xi, ga));
                            for cc in 0..3 {
                                store(
                                    7 + 3 * axis + cc,
                                    pauli(cc + 1, gi, ya) + pauli(cc + 1, xi, ga),
                                );
                            }
                        }
                    }
                }
                let (ci, ca) = (c.column(el.i), c.column(el.a));
                for a in 0..3 {
                    let mut value = zero;
                    for half in 0..2 {
                        let lo = half * m;
                        let bi = ci.rows(lo, m);
                        let ba = ca.rows(lo, m);
                        value += (bi.adjoint() * &mom[a] * ba)[(0, 0)];
                    }
                    momentum[e][a] = if el.flip { -value.conj() } else { value };
                }
            }
        }
        let kernel = if semilocal_on {
            let (rho, slope, _) =
                self.spinor_density(&state.coefficients, &state.occupations, gradient_on, false);
            Some(Jacobian::new(functional, gradient_on, &rho, &slope)?)
        } else {
            None
        };
        let kinetic: Vec<R> = elements
            .iter()
            .map(|el| state.eigenvalues[el.block][el.a] - state.eigenvalues[el.block][el.i])
            .collect();
        let mut a_matrix = Matrix::<R>::zeros(nu, nu);
        let mut b_matrix = Matrix::<R>::zeros(nu, nu);
        for e in 0..nu {
            a_matrix[(e, e)] = Complex::new(kinetic[e], R::ZERO);
        }
        let scale = R::constant(1. / total);
        if hartree_on || semilocal_on {
            let tests: Vec<(DMatrix<R>, DMatrix<R>)> = (0..nq)
                .map(|q| (plane(&re[q], nu, n), plane(&im[q], nu, n)))
                .collect();
            let chunk = ((256usize << 20) / (n * std::mem::size_of::<R>() * 2 * (nq + 1)).max(1))
                .clamp(1, 64);
            for conj in [false, true] {
                if conj && request.tda {
                    continue;
                }
                let sign = if conj { -R::ONE } else { R::ONE };
                let mut c0 = 0;
                while c0 < nu {
                    let c1 = (c0 + chunk).min(nu);
                    let cols = c1 - c0;
                    // Responses `[g][q][e]`, real and imaginary.
                    let mut resp_re = vec![R::ZERO; n * nq * cols];
                    let mut resp_im = vec![R::ZERO; n * nq * cols];
                    if hartree_on {
                        for e in c0..c1 {
                            let pr: Vec<R> = (0..n).map(|g| re[0][e + g * nu]).collect();
                            let pi: Vec<R> = (0..n).map(|g| sign * im[0][e + g * nu]).collect();
                            let (vr, vi) = Self::pair_potential(&self.es, &self.grid, &pr, &pi)?;
                            for g in 0..n {
                                resp_re[(g * nq) * cols + (e - c0)] += vr[g];
                                resp_im[(g * nq) * cols + (e - c0)] += vi[g];
                            }
                        }
                    }
                    if let Some(kernel) = &kernel {
                        let width = nq * cols;
                        let (re_ref, im_ref) = (&re, &im);
                        resp_re
                            .par_chunks_mut(width)
                            .zip(resp_im.par_chunks_mut(width))
                            .enumerate()
                            .for_each(|(g, (out_re, out_im))| {
                                if !kernel.live[g] {
                                    return;
                                }
                                let jac = &kernel.jac[g * nq * nq..(g + 1) * nq * nq];
                                for e in c0..c1 {
                                    for q in 0..nq {
                                        let (mut sr, mut si) = (R::ZERO, R::ZERO);
                                        for q2 in 0..nq {
                                            let j = jac[q * nq + q2];
                                            sr += j * re_ref[q2][e + g * nu];
                                            si += j * sign * im_ref[q2][e + g * nu];
                                        }
                                        out_re[q * cols + (e - c0)] += sr;
                                        out_im[q * cols + (e - c0)] += si;
                                    }
                                }
                            });
                    }
                    let mut block = Matrix::<R>::zeros(nu, cols);
                    for q in 0..nq {
                        let s_re =
                            DMatrix::from_fn(cols, n, |e, g| resp_re[(g * nq + q) * cols + e]);
                        let s_im =
                            DMatrix::from_fn(cols, n, |e, g| resp_im[(g * nq + q) * cols + e]);
                        block += cross_rect((&tests[q].0, &tests[q].1), (&s_re, &s_im), weight);
                    }
                    let target = if conj { &mut b_matrix } else { &mut a_matrix };
                    for r in 0..nu {
                        for c in 0..cols {
                            target[(r, c0 + c)] += block[(r, c)] * Complex::new(scale, R::ZERO);
                        }
                    }
                    c0 = c1;
                }
            }
        }
        if exchange_on {
            self.exchange_response_spinor(
                state,
                &elements,
                &occupied,
                (exact, omega),
                &mut a_matrix,
                &mut b_matrix,
                request.tda,
            )?;
        }
        let half = R::constant(0.5);
        let largest = |m: &Matrix<R>| m.iter().fold(R::ZERO, |a, z| a.larger(z.re.hyp(z.im)));
        let size = largest(&a_matrix);
        let skew = largest(&(&a_matrix - a_matrix.adjoint()));
        let hermiticity = if size > R::ZERO {
            (skew / size).report()
        } else {
            0.
        };
        let a_matrix = hermitize(&a_matrix);
        let b_matrix = (&b_matrix + b_matrix.transpose()).map(|z| z * Complex::new(half, R::ZERO));
        let onset = kinetic
            .iter()
            .fold(kinetic[0], |a, v| if *v < a { *v } else { a })
            .report();
        let (energies, x_vec, y_vec) = solve(&a_matrix, &b_matrix, request.tda)?;
        let norm = R::constant(1. / total.sqrt());
        let mut roots = vec![];
        for r in 0..energies.len() {
            let mut moment = [Complex::new(R::ZERO, R::ZERO); 3];
            let mut participation = R::ZERO;
            let mut best = (0usize, 0usize, 0usize, R::ZERO);
            let mut k_weights = vec![R::ZERO; nk];
            for (e, el) in elements.iter().enumerate() {
                let (x, y) = (x_vec[(e, r)], y_vec[(e, r)]);
                let weight_e = x.norm_sqr();
                for a in 0..3 {
                    let p = momentum[e][a];
                    moment[a] += (x.conj() * p.conj() + y.conj() * p) * Complex::new(norm, R::ZERO);
                }
                participation += weight_e * weight_e;
                k_weights[el.block] += weight_e;
                if weight_e > best.3 {
                    best = (el.block, el.i, el.a, weight_e);
                }
            }
            roots.push(Root {
                energy: energies[r].report(),
                moment: moment.map(|z| Complex::new(z.re.report(), z.im.report())),
                participation: if participation > R::ZERO {
                    (R::ONE / participation).report()
                } else {
                    0.
                },
                dominant: (best.0, best.1, best.2, best.3.report()),
                channel: 0,
                k_weights: k_weights.iter().map(|w| w.report()).collect(),
            });
        }
        let electrons = occupied
            .iter()
            .enumerate()
            .fold(R::ZERO, |sum, (b, o)| {
                sum + R::constant(*o as f64 * self.kpoints[b].weight)
            })
            .report();
        Ok(Response {
            roots,
            onset,
            transitions: nu,
            bands: vec![(occupied[0], m2 - occupied[0])],
            volume: self.grid.cell.volume,
            electrons,
            hermiticity,
            kpoints: request.mesh_points,
            blocks: nk,
        })
    }

    /// The exact-exchange terms of `A` and `B` of a hybrid at the Gamma point for spinors: those
    /// of the collinear response with the spin-summed pair densities `psi_p^+ psi_q`.
    #[allow(clippy::too_many_arguments)]
    fn exchange_response_spinor(
        &self,
        state: &SpinorState<R>,
        elements: &[Element],
        occupied: &[usize],
        (fraction, omega): (f64, f64),
        a_matrix: &mut Matrix<R>,
        b_matrix: &mut Matrix<R>,
        tda: bool,
    ) -> Result<()> {
        let n = self.grid.len();
        let m = self.m();
        let m2 = 2 * m;
        let es = self.exchange_es(omega);
        let vm = if omega > 0. {
            0.
        } else {
            super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors).0
        };
        let c = R::constant(fraction);
        let w = &self.weight;
        let o = occupied[0];
        let coefficients = &state.coefficients[0];
        let up = DMatrix::from_fn(m, m2, |r, j| coefficients[(r, j)]);
        let dn = DMatrix::from_fn(m, m2, |r, j| coefficients[(m + r, j)]);
        let bloch0 = self.bloch_k(0);
        let (ur, ui) = bloch0.value.bands(&up);
        let (dr, di) = bloch0.value.bands(&dn);
        let index = |i: usize, a: usize| -> Option<usize> {
            elements
                .iter()
                .position(|e| e.block == 0 && e.i == i && e.a == a && !e.flip)
        };
        let pair = |p: usize, q: usize| -> (Vec<R>, Vec<R>) {
            (
                (0..n)
                    .map(|g| {
                        ur[(g, p)] * ur[(g, q)]
                            + ui[(g, p)] * ui[(g, q)]
                            + dr[(g, p)] * dr[(g, q)]
                            + di[(g, p)] * di[(g, q)]
                    })
                    .collect(),
                (0..n)
                    .map(|g| {
                        ur[(g, p)] * ui[(g, q)] - ui[(g, p)] * ur[(g, q)] + dr[(g, p)] * di[(g, q)]
                            - di[(g, p)] * dr[(g, q)]
                    })
                    .collect(),
            )
        };
        let element = |x: usize, y: usize, vr: &[R], vi: &[R]| -> Complex<R> {
            let (ar, ai) = pair(x, y);
            let (mut sr, mut si) = (R::ZERO, R::ZERO);
            for g in 0..n {
                sr += w[g] * (ar[g] * vr[g] - ai[g] * vi[g]);
                si += w[g] * (ar[g] * vi[g] + ai[g] * vr[g]);
            }
            Complex::new(sr, si)
        };
        // A: -c (ab | ji).
        for j in 0..o {
            for i in 0..o {
                let (pr, pi) = pair(j, i);
                let (vr, vi) = Self::pair_potential(es, &self.grid, &pr, &pi)?;
                for a in o..m2 {
                    let Some(row) = index(i, a) else { continue };
                    for b in o..m2 {
                        let Some(col) = index(j, b) else { continue };
                        let value = element(a, b, &vr, &vi);
                        a_matrix[(row, col)] -= value * Complex::new(c, R::ZERO);
                    }
                }
                if i == j && vm != 0. {
                    for a in o..m2 {
                        if let Some(row) = index(i, a) {
                            a_matrix[(row, row)] += Complex::new(c * R::constant(vm), R::ZERO);
                        }
                    }
                }
            }
        }
        if !tda {
            // B: -c (aj | bi).
            for b in o..m2 {
                for i in 0..o {
                    let (pr, pi) = pair(b, i);
                    let (vr, vi) = Self::pair_potential(es, &self.grid, &pr, &pi)?;
                    for a in o..m2 {
                        let Some(row) = index(i, a) else { continue };
                        for j in 0..o {
                            let Some(col) = index(j, b) else { continue };
                            let value = element(a, j, &vr, &vi);
                            b_matrix[(row, col)] -= value * Complex::new(c, R::ZERO);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
