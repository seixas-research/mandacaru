//! Linear response of a crystal on the atom-centered grid at `q = 0`: the Tamm-Dancoff or Casida
//! excitations of a converged insulating state and their optical strengths.
//!
//! The response space is the vertical transitions `(k, i -> a)` of every k-point of the full
//! mesh (a point whose time-reversed partner is merged in the SCF list contributes both copies:
//! the partner's pair density is the conjugate one). The pair density `conj(psi_i) psi_a` of a
//! transition is periodic, so the Hartree change is the lattice multipole/Ewald map the SCF
//! uses (the mean of the map and its adjoint, the `G = 0` term dropped: the macroscopic field is
//! not part of the kernel, so the poles are those of the transverse dielectric function), the
//! semilocal change is the second derivative of the point function on the grid of the SCF and the
//! exact exchange of a hybrid (the Gamma point) is the pair-potential contraction the SCF forms.
//! The operator is the exact second derivative of the energy the SCF minimized. The matrices
//! are formed explicitly and diagonalized densely.
//!
//! `A[ia, jb] = (e_a - e_i) delta + (1/N) <conj(rho_ia) | f | rho_jb>`,
//! `B[ia, jb] = (1/N) <conj(rho_ia) | f | conj(rho_jb)>` with `N` the k-points of the full mesh;
//! a root is `(X, Y)` with `X^+ X - Y^+ Y = 1`, found from the Hermitian problem
//! `L^+ Sigma L u = w u` of the Cholesky factor `M = L L^+` of `[[A, B], [B*, A*]]`. The optical
//! matrix elements are the momentum ones of the grid, `p_ia = <i| -i grad |a>`.
mod folded;
pub mod gradient;
mod ibz;
mod irreps;
mod solvent;
mod spinor;
mod spinor_excited;

use super::{
    bloch::Cx,
    solid::{Solid, State},
};
use crate::atom_centered::engine::column_scaled;
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{gemm::real_product, linalg::eigen, Result};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::f64::consts::PI;

type Matrix<R> = DMatrix<Complex<R>>;

/// The kernel the response carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// The Kohn-Sham transitions only.
    Independent,
    /// The Hartree kernel (random-phase approximation).
    Hartree,
    /// Hartree, the adiabatic exchange-correlation kernel and the exact exchange of a hybrid.
    Adiabatic,
}

/// What to solve for.
#[derive(Clone, Debug)]
pub struct Request {
    pub tda: bool,
    pub kernel: Kernel,
    /// A spin-restricted state's spin-adapted triplet (no Hartree change, no dipole); the singlet
    /// otherwise. Ignored for two spin channels.
    pub triplet: bool,
    /// The roots reported (the optical spectrum uses all of them).
    pub roots: usize,
    /// The virtual bands kept per k-point (0: all).
    pub bands: usize,
    /// The points of the full mesh (the SCF list may merge a time-reversed pair).
    pub mesh_points: usize,
}

/// One root of the response.
#[derive(Clone, Debug)]
pub struct Root {
    /// Hartree.
    pub energy: f64,
    /// `<n| p_x |0>`, `y`, `z` per cell (atomic units, `1/sqrt(N)` included, the singlet's spin
    /// factor included).
    pub moment: [Complex<f64>; 3],
    /// `sum |X|^2` of the transitions of each k-point of the SCF list, and the largest transition
    /// `(block, i, a, weight)` (`i`, `a` are band indices).
    pub participation: f64,
    pub dominant: (usize, usize, usize, f64),
    pub channel: usize,
    pub k_weights: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Response {
    /// Every root, ascending.
    pub roots: Vec<Root>,
    /// The smallest transition energy of the Kohn-Sham spectrum (the optical gap onset).
    pub onset: f64,
    pub transitions: usize,
    /// `(valence, conduction)` band counts per spin channel at the first k-point.
    pub bands: Vec<(usize, usize)>,
    pub volume: f64,
    pub electrons: f64,
    pub hermiticity: f64,
    pub kpoints: usize,
    /// The k-points of the SCF list (blocks per spin channel).
    pub blocks: usize,
}

struct Element {
    block: usize,
    i: usize,
    a: usize,
    flip: bool,
    channel: usize,
}

/// The matrices and solutions of a response on the whole mesh, for the excited-state gradient.
struct Kept<R: MolecularReal> {
    elements: Vec<Element>,
    a: Matrix<R>,
    b: Matrix<R>,
    energies: Vec<R>,
    x: Matrix<R>,
    y: Matrix<R>,
}

/// The pair-density components of the transitions at the points: `[g * nu + e]`, re and im.
struct Pairs<R> {
    /// density, then (gradient functionals) its three derivatives, then (meta-GGA) the kinetic pair
    /// density.
    re: Vec<Vec<R>>,
    im: Vec<Vec<R>>,
}

/// The point kernel of the semilocal functional at the ground state.
struct PointKernel<R: GridReal> {
    gradient: bool,
    meta: bool,
    nv: usize,
    second: Vec<R>,
    first: Vec<R>,
    slopes: Vec<Vec<R>>,
    live: Vec<bool>,
}

/// The rVV10 pair term of the adiabatic kernel: the linearized pair sum about the ground total
/// density and the gradient of that density.
struct PairResponse<R: MolecularReal> {
    kernel: super::nonlocal::Kernel<R>,
    slope: [Vec<R>; 3],
}

impl<R: MolecularReal> PairResponse<R> {
    fn new(solid: &Solid<R>, b: f64, reach: f64, rho: &[R], slope: [Vec<R>; 3]) -> Self {
        let sigma: Vec<R> = (0..rho.len())
            .map(|g| (0..3).map(|a| slope[a][g] * slope[a][g]).sum::<R>())
            .collect();
        let kernel = super::nonlocal::Kernel::new(
            &solid.grid.points,
            &solid.weight,
            (rho, &sigma),
            (b, R::WEIGHT_CUTOFF),
            (&solid.grid.cell, reach),
        );
        Self { kernel, slope }
    }

    /// The change of the potential and of the gradient flux (per unit weight) for the change
    /// `dn` of the total density and `dg` of its gradient.
    fn apply(&self, dn: &[R], dg: &[Vec<R>; 3]) -> (Vec<R>, [Vec<R>; 3]) {
        let two = R::constant(2.);
        let n = dn.len();
        let d_sigma: Vec<R> = (0..n)
            .map(|g| two * (0..3).map(|a| self.slope[a][g] * dg[a][g]).sum::<R>())
            .collect();
        let (d_v, d_s) = self.kernel.apply(dn, &d_sigma);
        let flux = std::array::from_fn(|a| {
            (0..n)
                .map(|g| {
                    two * (d_s[g] * self.slope[a][g] + self.kernel.sigma_potential[g] * dg[a][g])
                })
                .collect()
        });
        (d_v, flux)
    }
}

fn packed(nv: usize, i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * nv - a * (a + 1) / 2 + b
}

/// The change of the point variables (`n`, gradient components, `tau` per spin).
#[derive(Clone, Copy)]
struct Delta<R> {
    n: [R; 2],
    grad: [[R; 3]; 2],
    tau: [R; 2],
}

#[derive(Clone, Copy)]
struct Out<R> {
    scalar: [R; 2],
    vector: [[R; 3]; 2],
    tau: [R; 2],
}

impl<R: MolecularReal> PointKernel<R> {
    fn new(
        functional: &str,
        rho: &[Vec<R>; 2],
        grad: &[[Vec<R>; 3]; 2],
        tau: &[Vec<R>; 2],
    ) -> Result<Self> {
        let kind = mandacaru_models::functional(functional)?.semilocal;
        let (gradient, meta) = (kind.gradient(), kind.meta());
        let nv = if meta { 7 } else { 5 };
        let plen = nv * (nv + 1) / 2;
        let n = rho[0].len();
        let mut second = vec![R::ZERO; n * plen];
        let mut first = vec![R::ZERO; if gradient { 3 * n } else { 0 }];
        let mut live = vec![false; n];
        let mut slopes: Vec<Vec<R>> = vec![];
        if gradient {
            for s in 0..2 {
                for a in 0..3 {
                    slopes.push(grad[s][a].clone());
                }
            }
        }
        for g in 0..n {
            let (up, dn) = (rho[0][g], rho[1][g]);
            if up + dn <= R::WEIGHT_CUTOFF {
                continue;
            }
            live[g] = true;
            let dot =
                |s: usize, t: usize| -> R { (0..3).map(|a| grad[s][a][g] * grad[t][a][g]).sum() };
            let sigma = if gradient {
                [dot(0, 0), dot(0, 1), dot(1, 1)]
            } else {
                [R::ZERO; 3]
            };
            let row = &mut second[g * plen..(g + 1) * plen];
            if meta {
                let (_, partials, hessian) = R::point_hessian_meta(
                    [up, dn, sigma[0], sigma[1], sigma[2], tau[0][g], tau[1][g]],
                    false,
                )?;
                for i in 0..7 {
                    for j in i..7 {
                        row[packed(7, i, j)] = hessian[i][j];
                    }
                }
                first[g * 3..g * 3 + 3].copy_from_slice(&partials[2..5]);
            } else {
                let (_, partials, hessian) =
                    R::point_hessian(kind, [up, dn, sigma[0], sigma[1], sigma[2]], false)?;
                for i in 0..5 {
                    for j in i..5 {
                        if (i < 2 && j < 2) || gradient {
                            row[packed(5, i, j)] = hessian[i][j];
                        }
                    }
                }
                if gradient {
                    first[g * 3..g * 3 + 3].copy_from_slice(&partials[2..5]);
                }
            }
        }
        Ok(Self {
            gradient,
            meta,
            nv,
            second,
            first,
            slopes,
            live,
        })
    }

    /// The change of the exchange-correlation fields at point `g` under the change `d`.
    fn respond(&self, g: usize, d: &Delta<R>) -> Out<R> {
        let mut out = Out {
            scalar: [R::ZERO; 2],
            vector: [[R::ZERO; 3]; 2],
            tau: [R::ZERO; 2],
        };
        if !self.live[g] {
            return out;
        }
        let nv = self.nv;
        let plen = nv * (nv + 1) / 2;
        let h = &self.second[g * plen..(g + 1) * plen];
        let two = R::constant(2.);
        let mut dx = [R::ZERO; 7];
        dx[0] = d.n[0];
        dx[1] = d.n[1];
        if self.meta {
            dx[5] = d.tau[0];
            dx[6] = d.tau[1];
        }
        if self.gradient {
            for a in 0..3 {
                let (u, dn) = (self.slopes[a][g], self.slopes[3 + a][g]);
                let (du, dd) = (d.grad[0][a], d.grad[1][a]);
                dx[2] += two * u * du;
                dx[3] += u * dd + dn * du;
                dx[4] += two * dn * dd;
            }
        }
        let response: [R; 7] = std::array::from_fn(|i| {
            if i < nv {
                (0..nv).map(|j| h[packed(nv, i, j)] * dx[j]).sum()
            } else {
                R::ZERO
            }
        });
        out.scalar = [response[0], response[1]];
        if self.meta {
            out.tau = [response[5], response[6]];
        }
        if self.gradient {
            let f = &self.first[g * 3..g * 3 + 3];
            for a in 0..3 {
                let (u, dn) = (self.slopes[a][g], self.slopes[3 + a][g]);
                let (du, dd) = (d.grad[0][a], d.grad[1][a]);
                out.vector[0][a] =
                    two * response[2] * u + two * f[0] * du + response[3] * dn + f[1] * dd;
                out.vector[1][a] =
                    two * response[4] * dn + two * f[2] * dd + response[3] * u + f[1] * du;
            }
        }
        out
    }
}

/// `conj(P) diag(w) S^T` of two complex row-sets stored as real planes (`rows x points`).
fn cross_rect<R: MolecularReal>(
    p: (&DMatrix<R>, &DMatrix<R>),
    s: (&DMatrix<R>, &DMatrix<R>),
    w: &[R],
) -> Matrix<R> {
    let (sr, si) = (column_scaled(s.0, w), column_scaled(s.1, w));
    let (pr, pi) = p;
    let re = real_product(pr, &sr.transpose()) + real_product(pi, &si.transpose());
    let im = real_product(pr, &si.transpose()) - real_product(pi, &sr.transpose());
    DMatrix::from_fn(re.nrows(), re.ncols(), |i, j| {
        Complex::new(re[(i, j)], im[(i, j)])
    })
}

fn plane<R: MolecularReal>(flat: &[R], rows: usize, n: usize) -> DMatrix<R> {
    DMatrix::from_column_slice(rows, n, flat)
}

fn hermitize<R: MolecularReal>(a: &Matrix<R>) -> Matrix<R> {
    (a + a.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO))
}

impl<R: MolecularReal> Solid<R> {
    /// The excitations of the converged state at `q = 0`.
    pub fn response(
        &self,
        state: &State<R>,
        functional: &str,
        request: &Request,
    ) -> Result<Response> {
        self.response_keeping(state, functional, request, None)
    }

    /// [`Self::response`], keeping the matrices and amplitudes in `keep` (a solid without a
    /// space group: every transition is a row).
    fn response_keeping(
        &self,
        state: &State<R>,
        functional: &str,
        request: &Request,
        keep: Option<&mut Option<Kept<R>>>,
    ) -> Result<Response> {
        let definition = mandacaru_models::functional(functional)?;
        let channels = state.channels;
        let nk = self.kpoints.len();
        let n = self.grid.len();
        let m = self.m();
        let degeneracy = state.degeneracy;
        let restricted = channels == 1;
        let exact = state.exchange_fraction;
        let omega = state.exchange_omega;
        let adiabatic = request.kernel == Kernel::Adiabatic;
        let hartree_on = request.kernel != Kernel::Independent;
        let semilocal_on = adiabatic;
        let exchange_on = adiabatic && exact > 0.;
        // A lone point (Gamma, or the zone-boundary point a shifted mesh folds onto) has periodic
        // pair densities: the pairs of one k-point are the whole exchange.
        if exchange_on && !self.exact_on_mesh() && nk != 1 {
            return Err(invalid(
                "the exact-exchange response of a crystal is built for one k-point: fold the mesh into a supercell",
            ));
        }
        if exchange_on && self.fit_active() {
            return Err(invalid(
                "the exact-exchange response is built for the exact pair integrals, not for a density fit",
            ));
        }
        // The occupied bands of each block (an insulator: whole bands).
        let mut occupied = vec![];
        for b in 0..channels * nk {
            let occ = &state.occupations[b];
            let mut o = 0;
            for f in occ {
                if *f > R::constant(0.5 * degeneracy) {
                    o += 1;
                } else if *f > R::constant(1e-7) {
                    return Err(invalid(
                        "the response of a crystal needs whole occupied bands: a partly filled band (a metal, or a smearing width comparable to the gap) has no vertical transitions in this solver",
                    ));
                }
            }
            occupied.push(o);
        }
        // A metal fills the points of a mesh unequally: the crystal as a whole needs both.
        if occupied.iter().all(|&o| o >= m) || (channels == 1 && occupied.iter().all(|&o| o == 0)) {
            return Err(invalid(
                "the crystal has no occupied or no empty bands to excite between",
            ));
        }
        let total = request.mesh_points.max(1) as f64;
        // A solid built on its space group holds the irreducible points: the transitions of the
        // others are their images (`ibz`).
        let unfold = if self.sym.is_some() {
            Some(ibz::Unfold::new(self, request.mesh_points).ok_or_else(|| {
                invalid("the k mesh of the response is not the image of the irreducible points")
            })?)
        } else {
            None
        };
        let mut elements: Vec<Element> = vec![];
        for channel in 0..channels {
            for b in channel * nk..(channel + 1) * nk {
                let k = b % nk;
                let doubled =
                    unfold.is_none() && (self.kpoints[k].weight * total - 2.).abs() < 1e-6;
                let o = occupied[b];
                let top = if request.bands == 0 {
                    m
                } else {
                    (o + request.bands).min(m)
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
                                channel,
                            });
                        }
                    }
                }
            }
        }
        let nu = elements.len();
        let gradient_on = semilocal_on && {
            let kind = definition.semilocal;
            kind.gradient()
        };
        let meta_on = semilocal_on && definition.semilocal.meta();
        let ncomp = 1 + if gradient_on { 3 } else { 0 } + usize::from(meta_on);
        let bytes = nu * n * ncomp * 2 * std::mem::size_of::<R>();
        if bytes > 3 << 30 {
            return Err(invalid(format!(
                "the response needs {} MB of pair densities ({} transitions on {} points): use fewer virtual bands (`bands`), a smaller cell or a coarser grid level",
                bytes >> 20,
                nu,
                n
            )));
        }
        let weight = &self.weight;
        // The ground-state spin densities, gradients and kinetic densities at the points, and the
        // pair densities of the transitions.
        let half = R::constant(0.5);
        let mut rho_c = vec![vec![R::ZERO; n]; channels];
        let mut grho_c: Vec<[Vec<R>; 3]> = (0..channels)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
            .collect();
        let mut tau_c = vec![vec![R::ZERO; n]; channels];
        let mut pairs = Pairs::<R> {
            re: (0..ncomp).map(|_| vec![R::ZERO; nu * n]).collect(),
            im: (0..ncomp).map(|_| vec![R::ZERO; nu * n]).collect(),
        };
        let mut by_block: Vec<Vec<usize>> = vec![vec![]; channels * nk];
        for (e, el) in elements.iter().enumerate() {
            by_block[el.block].push(e);
        }
        let need_ground = semilocal_on;
        // Momentum matrix elements of every transition.
        let mut momentum: Vec<[Complex<R>; 3]> = vec![[Complex::new(R::ZERO, R::ZERO); 3]; nu];
        for b in 0..channels * nk {
            let (k, ch) = (b % nk, b / nk);
            let bloch = self.bloch_k(k);
            let c = &state.coefficients[b];
            let (vr, vi) = bloch.value.bands(c);
            let grads: Vec<(DMatrix<R>, DMatrix<R>)> = if gradient_on || meta_on {
                (0..3).map(|a| bloch.gradient[a].bands(c)).collect()
            } else {
                vec![]
            };
            if need_ground {
                let wk = R::constant(self.kpoints[k].weight);
                for i in 0..occupied[b] {
                    let f = wk * state.occupations[b][i];
                    for g in 0..n {
                        rho_c[ch][g] += f * (vr[(g, i)] * vr[(g, i)] + vi[(g, i)] * vi[(g, i)]);
                        if gradient_on || meta_on {
                            for a in 0..3 {
                                let (dr, di) = (&grads[a].0, &grads[a].1);
                                grho_c[ch][a][g] += f
                                    * R::constant(2.)
                                    * (vr[(g, i)] * dr[(g, i)] + vi[(g, i)] * di[(g, i)]);
                                tau_c[ch][g] +=
                                    f * half * (dr[(g, i)] * dr[(g, i)] + di[(g, i)] * di[(g, i)]);
                            }
                        }
                    }
                }
            }
            // The momentum matrices of the block's basis.
            let mom: Vec<Matrix<R>> = (0..3)
                .map(|a| {
                    let cross = Cx::cross(&bloch.value, &bloch.gradient[a], weight);
                    cross.map(|z| Complex::new(z.im, -z.re))
                })
                .collect();
            for &e in &by_block[b] {
                let el = &elements[e];
                let sign = if el.flip { -R::ONE } else { R::ONE };
                for g in 0..n {
                    let (ir, ii) = (vr[(g, el.i)], vi[(g, el.i)]);
                    let (ar, ai) = (vr[(g, el.a)], vi[(g, el.a)]);
                    // conj(psi_i) psi_a
                    let (pr, pi) = (ir * ar + ii * ai, ir * ai - ii * ar);
                    pairs.re[0][e + g * nu] = pr;
                    pairs.im[0][e + g * nu] = sign * pi;
                    let mut comp = 1;
                    if gradient_on {
                        for a in 0..3 {
                            let (dr, di) = (&grads[a].0, &grads[a].1);
                            let (jr, ji) = (dr[(g, el.i)], di[(g, el.i)]);
                            let (kr, ki) = (dr[(g, el.a)], di[(g, el.a)]);
                            // conj(grad psi_i) psi_a + conj(psi_i) grad psi_a
                            let re = jr * ar + ji * ai + ir * kr + ii * ki;
                            let im = jr * ai - ji * ar + ir * ki - ii * kr;
                            pairs.re[comp + a][e + g * nu] = re;
                            pairs.im[comp + a][e + g * nu] = sign * im;
                        }
                        comp += 3;
                    }
                    if meta_on {
                        let (mut re, mut im) = (R::ZERO, R::ZERO);
                        for a in 0..3 {
                            let (dr, di) = (&grads[a].0, &grads[a].1);
                            let (jr, ji) = (dr[(g, el.i)], di[(g, el.i)]);
                            let (kr, ki) = (dr[(g, el.a)], di[(g, el.a)]);
                            re += jr * kr + ji * ki;
                            im += jr * ki - ji * kr;
                        }
                        pairs.re[comp][e + g * nu] = half * re;
                        pairs.im[comp][e + g * nu] = sign * half * im;
                    }
                }
                let ci = c.column(el.i);
                let ca = c.column(el.a);
                for a in 0..3 {
                    let value = (ci.adjoint() * &mom[a] * ca)[(0, 0)];
                    momentum[e][a] = if el.flip { -value.conj() } else { value };
                }
            }
        }
        let layout = ibz::Layout::Collinear {
            gradient: gradient_on,
            meta: meta_on,
        };
        if let (Some(unfold), true) = (&unfold, need_ground) {
            for c in 0..channels {
                let mut fields = vec![std::mem::take(&mut rho_c[c])];
                if gradient_on {
                    fields.extend(grho_c[c].iter_mut().map(std::mem::take));
                }
                if meta_on {
                    fields.push(std::mem::take(&mut tau_c[c]));
                }
                unfold.symmetrize(layout, &mut fields);
                let mut fields = fields.into_iter();
                rho_c[c] = fields.next().unwrap_or_default();
                if gradient_on {
                    for a in 0..3 {
                        grho_c[c][a] = fields.next().unwrap_or_default();
                    }
                }
                if meta_on {
                    tau_c[c] = fields.next().unwrap_or_default();
                }
            }
        }
        // The full transition space over the mesh and the rows formed on it.
        let folded: Option<(ibz::Unfold<R>, ibz::Space<R>, Vec<ibz::Channel<R>>)> = match unfold {
            Some(unfold) => {
                let blocks: Vec<ibz::Channel<R>> = (0..channels)
                    .map(|c| {
                        let mut span = vec![];
                        let mut at = elements.iter().position(|e| e.channel == c).unwrap_or(0);
                        let window: Vec<(usize, usize)> = (0..nk)
                            .map(|k| {
                                let o = occupied[c * nk + k];
                                let top = if request.bands == 0 {
                                    m
                                } else {
                                    (o + request.bands).min(m)
                                };
                                span.push(at..at + o * (top - o));
                                at += o * (top - o);
                                (o, top)
                            })
                            .collect();
                        ibz::Channel {
                            span,
                            window,
                            coefficients: &state.coefficients[c * nk..(c + 1) * nk],
                        }
                    })
                    .collect();
                let space = ibz::Space::new(&unfold, &blocks)?;
                Some((unfold, space, blocks))
            }
            None => None,
        };
        let spin_density = |c: usize, g: usize| -> (R, [R; 3], R) {
            if restricted {
                (
                    rho_c[0][g] * half,
                    [
                        grho_c[0][0][g] * half,
                        grho_c[0][1][g] * half,
                        grho_c[0][2][g] * half,
                    ],
                    tau_c[0][g] * half,
                )
            } else {
                (
                    rho_c[c][g],
                    [grho_c[c][0][g], grho_c[c][1][g], grho_c[c][2][g]],
                    tau_c[c][g],
                )
            }
        };
        let kernel = if semilocal_on {
            let rho: [Vec<R>; 2] =
                std::array::from_fn(|c| (0..n).map(|g| spin_density(c, g).0).collect());
            let grad: [[Vec<R>; 3]; 2] = std::array::from_fn(|c| {
                std::array::from_fn(|a| (0..n).map(|g| spin_density(c, g).1[a]).collect())
            });
            let tau: [Vec<R>; 2] =
                std::array::from_fn(|c| (0..n).map(|g| spin_density(c, g).2).collect());
            Some(PointKernel::new(functional, &rho, &grad, &tau)?)
        } else {
            None
        };
        let pair_response = match definition.nonlocal_b {
            Some(b) if semilocal_on => {
                let spins: Vec<(R, [R; 3])> = (0..n)
                    .map(|g| {
                        let (up, down) = (spin_density(0, g), spin_density(1, g));
                        (up.0 + down.0, std::array::from_fn(|a| up.1[a] + down.1[a]))
                    })
                    .collect();
                let rho: Vec<R> = spins.iter().map(|s| s.0).collect();
                let slope = std::array::from_fn(|a| spins.iter().map(|s| s.1[a]).collect());
                Some(PairResponse::new(
                    self,
                    b,
                    state.nonlocal_reach,
                    &rho,
                    slope,
                ))
            }
            _ => None,
        };
        // The spin pattern of a transition's change of the two spin densities.
        let pattern = |channel: usize| -> [R; 2] {
            if restricted {
                [R::ONE, if request.triplet { -R::ONE } else { R::ONE }]
            } else if channel == 0 {
                [R::ONE, R::ZERO]
            } else {
                [R::ZERO, R::ONE]
            }
        };
        let kinetic: Vec<R> = elements
            .iter()
            .map(|el| {
                let (k, o) = (el.block % nk, el.block);
                let _ = k;
                state.eigenvalues[o][el.a] - state.eigenvalues[o][el.i]
            })
            .collect();
        let (n_rows, n_full) = folded
            .as_ref()
            .map_or((nu, nu), |f| (f.1.rows.len(), f.1.full.len()));
        let mut a_matrix = Matrix::<R>::zeros(n_rows, n_full);
        let mut b_matrix = Matrix::<R>::zeros(n_rows, n_full);
        match &folded {
            Some((_, space, _)) => {
                for (row, &f) in space.rows.iter().enumerate() {
                    a_matrix[(row, f)] = Complex::new(kinetic[space.full[f].2], R::ZERO);
                }
            }
            None => {
                for e in 0..nu {
                    a_matrix[(e, e)] = Complex::new(kinetic[e], R::ZERO);
                }
            }
        }
        let scale = R::constant(1. / total);
        // Rows of each spin channel (the test side of the kernel).
        let row_range: Vec<std::ops::Range<usize>> = (0..channels)
            .map(|c| {
                let lo = elements.iter().position(|e| e.channel == c).unwrap_or(0);
                let hi = elements
                    .iter()
                    .rposition(|e| e.channel == c)
                    .map_or(0, |v| v + 1);
                lo..hi
            })
            .collect();
        let planes_of = |comp: usize, rows: std::ops::Range<usize>| -> (DMatrix<R>, DMatrix<R>) {
            let full_re = plane(&pairs.re[comp], nu, n);
            let full_im = plane(&pairs.im[comp], nu, n);
            (
                full_re.rows(rows.start, rows.len()).into_owned(),
                full_im.rows(rows.start, rows.len()).into_owned(),
            )
        };
        if hartree_on || semilocal_on {
            // The test planes per channel and component.
            let tests: Vec<Vec<(DMatrix<R>, DMatrix<R>)>> = match &folded {
                Some((unfold, space, _)) => {
                    space.tests(unfold, layout, (&pairs.re, &pairs.im), nu, n)
                }
                None => (0..channels)
                    .map(|c| {
                        (0..ncomp)
                            .map(|k| planes_of(k, row_range[c].clone()))
                            .collect()
                    })
                    .collect(),
            };
            let chunk = ((256usize << 20)
                / (n * std::mem::size_of::<R>() * 2 * (ncomp + 1) * channels).max(1))
            .clamp(1, 64);
            let mut c0 = 0;
            while c0 < nu {
                let c1 = (c0 + chunk).min(nu);
                let cols = c1 - c0;
                // The Hartree potential of each column's total density change. The conjugate
                // pass negates the imaginary rows and the kernel is real and linear, so it
                // takes the same potentials with that sign.
                let mut rows: Vec<(usize, bool, R)> = vec![];
                let mut potentials = DMatrix::<R>::zeros(0, 0);
                if hartree_on {
                    // The columns' densities go through the lattice map together, one row
                    // each and one more for an imaginary part that is not negligible: what
                    // depends on the geometry alone is then formed once for all of them.
                    for e in c0..c1 {
                        let pat = pattern(elements[e].channel);
                        let total_pat = pat[0] + pat[1];
                        if total_pat == R::ZERO {
                            continue;
                        }
                        rows.push((e, false, total_pat));
                        let small = R::constant(1e-9);
                        if (0..n).any(|g| (total_pat * pairs.im[0][e + g * nu]).mag() > small) {
                            rows.push((e, true, total_pat));
                        }
                    }
                    if !rows.is_empty() {
                        let densities = DMatrix::<R>::from_fn(rows.len(), n, |row, g| {
                            let (e, imaginary, factor) = rows[row];
                            let plane = if imaginary { &pairs.im } else { &pairs.re };
                            factor * plane[0][e + g * nu]
                        });
                        potentials =
                            match self.es.mean_potential_exact(&self.grid, &densities, None)? {
                                Some(v) => v,
                                // The cached tables of the images: one density at a time.
                                None => {
                                    let mut v = DMatrix::<R>::zeros(rows.len(), n);
                                    for p in 0..rows.len() {
                                        let x: Vec<R> = densities.row(p).iter().copied().collect();
                                        let one = Self::mean_potential(&self.es, &self.grid, &x)?;
                                        for (g, value) in one.into_iter().enumerate() {
                                            v[(p, g)] = value;
                                        }
                                    }
                                    v
                                }
                            };
                    }
                }
                for conj in [false, true] {
                    if conj && request.tda {
                        continue;
                    }
                    // Responses [channel][component] real/imag flat `[g * cols + e]`.
                    let mut resp_re: Vec<Vec<Vec<R>>> =
                        vec![vec![vec![R::ZERO; cols * n]; ncomp]; channels];
                    let mut resp_im = resp_re.clone();
                    for (row, &(e, imaginary, _)) in rows.iter().enumerate() {
                        if !imaginary {
                            self.es
                                .exchange_points
                                .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                        }
                        let target = if imaginary {
                            &mut resp_im
                        } else {
                            &mut resp_re
                        };
                        let negate = imaginary && conj;
                        for plane in target.iter_mut() {
                            for g in 0..n {
                                let v = potentials[(row, g)];
                                plane[0][g * cols + (e - c0)] += if negate { -v } else { v };
                            }
                        }
                    }
                    if let Some(kernel) = &kernel {
                        for e in c0..c1 {
                            let pat = pattern(elements[e].channel);
                            let sign = if conj { -R::ONE } else { R::ONE };
                            for g in 0..n {
                                if !kernel.live[g] {
                                    continue;
                                }
                                for part in 0..2 {
                                    let src = if part == 0 { &pairs.re } else { &pairs.im };
                                    let s = if part == 0 { R::ONE } else { sign };
                                    let at = |comp: usize| s * src[comp][e + g * nu];
                                    let mut d = Delta {
                                        n: [pat[0] * at(0), pat[1] * at(0)],
                                        grad: [[R::ZERO; 3]; 2],
                                        tau: [R::ZERO; 2],
                                    };
                                    let mut comp = 1;
                                    if gradient_on {
                                        for a in 0..3 {
                                            d.grad[0][a] = pat[0] * at(comp + a);
                                            d.grad[1][a] = pat[1] * at(comp + a);
                                        }
                                        comp += 3;
                                    }
                                    if meta_on {
                                        d.tau = [pat[0] * at(comp), pat[1] * at(comp)];
                                    }
                                    let out = kernel.respond(g, &d);
                                    let target = if part == 0 {
                                        &mut resp_re
                                    } else {
                                        &mut resp_im
                                    };
                                    for ch in 0..channels {
                                        // The closed-shell rows test the up channel.
                                        let sp = ch;
                                        target[ch][0][g * cols + (e - c0)] += out.scalar[sp];
                                        let mut comp = 1;
                                        if gradient_on {
                                            for a in 0..3 {
                                                target[ch][comp + a][g * cols + (e - c0)] +=
                                                    out.vector[sp][a];
                                            }
                                            comp += 3;
                                        }
                                        if meta_on {
                                            target[ch][comp][g * cols + (e - c0)] += out.tau[sp];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // The rVV10 pair term sees the change of the total density alone.
                    if let Some(pair) = &pair_response {
                        for e in c0..c1 {
                            let pat = pattern(elements[e].channel);
                            let total_pat = pat[0] + pat[1];
                            if total_pat == R::ZERO {
                                continue;
                            }
                            for part in 0..2 {
                                let (src, sign) = if part == 0 {
                                    (&pairs.re, total_pat)
                                } else {
                                    (&pairs.im, if conj { -total_pat } else { total_pat })
                                };
                                let column = |comp: usize| -> Vec<R> {
                                    (0..n).map(|g| sign * src[comp][e + g * nu]).collect()
                                };
                                let dg = std::array::from_fn(|a| column(1 + a));
                                let (dv, flux) = pair.apply(&column(0), &dg);
                                let target = if part == 0 {
                                    &mut resp_re
                                } else {
                                    &mut resp_im
                                };
                                for out in target.iter_mut() {
                                    for g in 0..n {
                                        out[0][g * cols + (e - c0)] += dv[g];
                                        for a in 0..3 {
                                            out[1 + a][g * cols + (e - c0)] += flux[a][g];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Contract with the test planes of each channel's rows.
                    if let Some((unfold, space, blocks)) = &folded {
                        let target = if conj { &mut b_matrix } else { &mut a_matrix };
                        space.contract(
                            unfold,
                            layout,
                            blocks,
                            (c0, c1),
                            (&resp_re, &resp_im),
                            &tests,
                            weight,
                            scale,
                            target,
                        );
                        continue;
                    }
                    for ch in 0..channels {
                        let rows = row_range[ch].clone();
                        if rows.is_empty() {
                            continue;
                        }
                        let mut block = Matrix::<R>::zeros(rows.len(), cols);
                        for comp in 0..ncomp {
                            let s = (
                                plane(&resp_re[ch][comp], cols, n),
                                plane(&resp_im[ch][comp], cols, n),
                            );
                            block += cross_rect(
                                (&tests[ch][comp].0, &tests[ch][comp].1),
                                (&s.0, &s.1),
                                weight,
                            );
                        }
                        let target = if conj { &mut b_matrix } else { &mut a_matrix };
                        for (r, row) in rows.clone().enumerate() {
                            for c in 0..cols {
                                target[(row, c0 + c)] +=
                                    block[(r, c)] * Complex::new(scale, R::ZERO);
                            }
                        }
                    }
                }
                c0 = c1;
            }
        }
        if adiabatic {
            // The `+U` shells: the constant linear map of the occupation change of each shell.
            match &folded {
                Some((unfold, space, _)) if self.has_hubbard() => {
                    // The images of the solved blocks at every point of the mesh.
                    let np = unfold.points.len();
                    let shells = self
                        .lift_shells
                        .as_ref()
                        .ok_or_else(|| invalid("the +U shells cannot be turned by the group"))?;
                    let images: Vec<(usize, Matrix<R>)> = (0..channels)
                        .flat_map(|c| unfold.points.iter().map(move |p| (c, p)))
                        .map(|(c, p)| {
                            let turn = self.orbital_lift(shells, p.source, p.op);
                            (c * nk + p.source, turn)
                        })
                        .collect();
                    let transitions: Vec<_> = space
                        .full
                        .iter()
                        .map(|&(c, p, e)| {
                            let el = &elements[e];
                            (c * np + p, el.i, el.a, unfold.points[p].reverse, c)
                        })
                        .collect();
                    if let Some((a_add, b_add)) = self.hubbard_pair_kernel_images(
                        state,
                        Some(&images),
                        &transitions,
                        request.triplet,
                        request.tda,
                        scale,
                    )? {
                        for (row, &f) in space.rows.iter().enumerate() {
                            for col in 0..n_full {
                                a_matrix[(row, col)] += a_add[(f, col)];
                                b_matrix[(row, col)] += b_add[(f, col)];
                            }
                        }
                    }
                }
                _ => {
                    let transitions: Vec<_> = elements
                        .iter()
                        .map(|e| (e.block, e.i, e.a, e.flip, e.channel))
                        .collect();
                    if let Some((a_add, b_add)) = self.hubbard_pair_kernel(
                        state,
                        transitions.as_slice(),
                        request.triplet,
                        request.tda,
                        scale,
                    )? {
                        a_matrix += a_add;
                        b_matrix += b_add;
                    }
                }
            }
        }
        if exchange_on && self.exact_on_mesh() {
            let (terms, rows): (Vec<_>, Vec<_>) = match &folded {
                Some((unfold, space, _)) => (
                    space
                        .full
                        .iter()
                        .map(|&(c, p, e)| {
                            let (point, el) = (unfold.points[p], &elements[e]);
                            super::exact_k::Term {
                                block: c * nk + point.source,
                                op: point.op,
                                anti: point.reverse,
                                i: el.i,
                                a: el.a,
                                channel: c,
                            }
                        })
                        .collect(),
                    space.rows.clone(),
                ),
                None => (
                    elements
                        .iter()
                        .map(|el| super::exact_k::Term {
                            block: el.block,
                            op: 0,
                            anti: el.flip,
                            i: el.i,
                            a: el.a,
                            channel: el.channel,
                        })
                        .collect(),
                    (0..elements.len()).collect(),
                ),
            };
            self.exchange_response_mesh(
                &state.coefficients,
                &terms,
                &rows,
                (exact, omega),
                request.mesh_points.max(1),
                request.tda,
                (&mut a_matrix, &mut b_matrix),
            )?;
        } else if exchange_on {
            match &folded {
                Some((_, space, _)) => {
                    // The Gamma point: the full space is the irreducible one.
                    let mut a_add = Matrix::<R>::zeros(nu, nu);
                    let mut b_add = Matrix::<R>::zeros(nu, nu);
                    self.exchange_response(
                        state,
                        &elements,
                        &occupied,
                        (exact, omega),
                        &mut a_add,
                        &mut b_add,
                        request.tda,
                    )?;
                    for (row, &f) in space.rows.iter().enumerate() {
                        for col in 0..n_full {
                            a_matrix[(row, col)] += a_add[(f, col)];
                            b_matrix[(row, col)] += b_add[(f, col)];
                        }
                    }
                }
                None => self.exchange_response(
                    state,
                    &elements,
                    &occupied,
                    (exact, omega),
                    &mut a_matrix,
                    &mut b_matrix,
                    request.tda,
                )?,
            }
        }
        let onset = kinetic
            .iter()
            .fold(kinetic[0], |a, v| if *v < a { *v } else { a })
            .report();
        let (energies, x_vec, y_vec, hermiticity) = match &folded {
            Some((unfold, space, _)) => {
                let solved = space.solve(&a_matrix, &b_matrix, request.tda, solve)?;
                if let Some(keep) = keep {
                    // The images of the transitions at every point of the mesh (`block` counts
                    // the points of the unfolding), for `Solid::response_on_group`.
                    let (a, b) = space.assemble(&a_matrix, &b_matrix);
                    let images = space.full.iter().map(|&(c, p, e)| Element {
                        block: c * unfold.points.len() + p,
                        flip: false,
                        channel: c,
                        ..elements[e]
                    });
                    *keep = Some(Kept {
                        elements: images.collect(),
                        a,
                        b,
                        energies: solved.0.clone(),
                        x: solved.1.clone(),
                        y: solved.2.clone(),
                    });
                }
                solved
            }
            None => {
                // The distance of the raw A from its Hermitian part is the quadrature noise of the
                // kernel.
                let largest =
                    |m: &Matrix<R>| m.iter().fold(R::ZERO, |a, z| a.larger(z.re.hyp(z.im)));
                let size = largest(&a_matrix);
                let skew = largest(&(&a_matrix - a_matrix.adjoint()));
                let hermiticity = if size > R::ZERO {
                    (skew / size).report()
                } else {
                    0.
                };
                let a_matrix = hermitize(&a_matrix);
                let b_matrix =
                    (&b_matrix + b_matrix.transpose()).map(|z| z * Complex::new(half, R::ZERO));
                let (energies, x_vec, y_vec) = solve(&a_matrix, &b_matrix, request.tda)?;
                if let Some(keep) = keep {
                    *keep = Some(Kept {
                        elements: elements.iter().map(|e| Element { ..*e }).collect(),
                        a: a_matrix,
                        b: b_matrix,
                        energies: energies.clone(),
                        x: x_vec.clone(),
                        y: y_vec.clone(),
                    });
                }
                (energies, x_vec, y_vec, hermiticity)
            }
        };
        // The transitions of the whole mesh and their momentum elements.
        let (elements, momentum) = match &folded {
            Some((unfold, space, _)) => space
                .full
                .iter()
                .map(|&(c, p, e)| {
                    let el = &elements[e];
                    let element = Element {
                        block: c * nk + unfold.points[p].source,
                        i: el.i,
                        a: el.a,
                        flip: false,
                        channel: c,
                    };
                    (element, unfold.momentum(p, momentum[e]))
                })
                .unzip(),
            None => (elements, momentum),
        };
        let nu = elements.len();
        let n_roots = energies.len();
        // The transition moments and the participation.
        let singlet_factor = if restricted {
            if request.triplet {
                0.
            } else {
                std::f64::consts::SQRT_2
            }
        } else {
            1.
        };
        let norm = R::constant(singlet_factor / total.sqrt());
        let mut roots = vec![];
        for r in 0..n_roots {
            let mut moment = [Complex::new(R::ZERO, R::ZERO); 3];
            let mut participation = R::ZERO;
            let mut best = (0usize, 0usize, 0usize, R::ZERO);
            let mut k_weights = vec![R::ZERO; nk * channels];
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
                channel: if restricted {
                    0
                } else {
                    elements
                        .iter()
                        .find(|e| e.block == best.0)
                        .map_or(0, |e| e.channel)
                },
                k_weights: k_weights.iter().map(|w| w.report()).collect(),
            });
        }
        let bands = (0..channels)
            .map(|c| {
                let o = occupied[c * nk];
                (o, m - o)
            })
            .collect();
        let electrons = occupied
            .iter()
            .enumerate()
            .fold(R::ZERO, |sum, (b, o)| {
                sum + R::constant(*o as f64 * self.kpoints[b % nk].weight * degeneracy)
            })
            .report();
        Ok(Response {
            roots,
            onset,
            transitions: nu,
            bands,
            // The cell as given (on a chain or a layer `volume` is the box of the truncation).
            volume: self.grid.cell.given_volume(),
            electrons,
            hermiticity,
            kpoints: request.mesh_points,
            blocks: nk,
        })
    }

    /// The exact-exchange terms of `A` and `B` of a hybrid at the Gamma point:
    /// `A[ia, jb] -= c (ab | ji)`, `B[ia, jb] -= c (aj | bi)` with the pair potentials of the
    /// SCF's exchange, and the isolated-hole term `+ c v_M delta_ij delta_ab` of the unscreened
    /// kernel.
    #[allow(clippy::too_many_arguments)]
    fn exchange_response(
        &self,
        state: &State<R>,
        elements: &[Element],
        occupied: &[usize],
        (fraction, omega): (f64, f64),
        a_matrix: &mut Matrix<R>,
        b_matrix: &mut Matrix<R>,
        tda: bool,
    ) -> Result<()> {
        let n = self.grid.len();
        let m = self.m();
        let es = self.exchange_es(omega);
        let vm = if omega > 0. {
            0.
        } else {
            super::exchange::madelung(&self.grid.cell, &self.es.gvectors).0
        };
        let c = R::constant(fraction);
        let w = &self.weight;
        for block in 0..state.coefficients.len() {
            let o = occupied[block];
            let (pr, pi) = self.bloch_k(0).value.bands(&state.coefficients[block]);
            let index = |i: usize, a: usize| -> Option<usize> {
                elements
                    .iter()
                    .position(|e| e.block == block && e.i == i && e.a == a && !e.flip)
            };
            let pair = |p: usize, q: usize| -> (Vec<R>, Vec<R>) {
                // conj(psi_p) psi_q
                (
                    (0..n)
                        .map(|g| pr[(g, p)] * pr[(g, q)] + pi[(g, p)] * pi[(g, q)])
                        .collect(),
                    (0..n)
                        .map(|g| pr[(g, p)] * pi[(g, q)] - pi[(g, p)] * pr[(g, q)])
                        .collect(),
                )
            };
            // <psi_x| V |psi_y> over the grid for every x in `lo`, y in `hi` (the potential
            // `(vr, vi)`): conj(psi_x) psi_y V.
            let element = |x: usize, y: usize, vr: &[R], vi: &[R]| -> Complex<R> {
                let (mut re, mut im) = (R::ZERO, R::ZERO);
                for g in 0..n {
                    let (ar, ai) = (
                        pr[(g, x)] * pr[(g, y)] + pi[(g, x)] * pi[(g, y)],
                        pr[(g, x)] * pi[(g, y)] - pi[(g, x)] * pr[(g, y)],
                    );
                    re += w[g] * (ar * vr[g] - ai * vi[g]);
                    im += w[g] * (ar * vi[g] + ai * vr[g]);
                }
                Complex::new(re, im)
            };
            // A: -c (ab | ji): for each occupied pair (j, i) the virtual-virtual elements.
            // The potentials of the occupied `i` of one `j` go through the lattice map together.
            for j in 0..o {
                let pairs: Vec<(Vec<R>, Vec<R>)> = (0..o).map(|i| pair(j, i)).collect();
                let potentials = Self::pair_potentials_at(es, &self.grid, None, &pairs)?;
                for (i, (vr, vi)) in potentials.into_iter().enumerate() {
                    for a in o..m {
                        let Some(row) = index(i, a) else { continue };
                        for b in o..m {
                            let Some(col) = index(j, b) else { continue };
                            let value = element(a, b, &vr, &vi);
                            a_matrix[(row, col)] -= value * Complex::new(c, R::ZERO);
                        }
                    }
                    if i == j && vm != 0. {
                        for a in o..m {
                            if let Some(row) = index(i, a) {
                                a_matrix[(row, row)] += Complex::new(c * R::constant(vm), R::ZERO);
                            }
                        }
                    }
                }
            }
            if !tda {
                // B: -c (aj | bi): for each (b, i) the potential of conj(psi_b) psi_i.
                for b in o..m {
                    let pairs: Vec<(Vec<R>, Vec<R>)> = (0..o).map(|i| pair(b, i)).collect();
                    let potentials = Self::pair_potentials_at(es, &self.grid, None, &pairs)?;
                    for (i, (vr, vi)) in potentials.into_iter().enumerate() {
                        for a in o..m {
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
        }
        Ok(())
    }
}

/// The diagonal of `A` in ascending order with its places when `A` is real diagonal and `B` is
/// zero, else `None`.
fn diagonal_roots<R: MolecularReal>(a: &Matrix<R>, b: &Matrix<R>) -> Option<Vec<(R, usize)>> {
    let zero = |z: &Complex<R>| z.re == R::ZERO && z.im == R::ZERO;
    let nu = a.nrows();
    if !b.iter().all(zero) {
        return None;
    }
    for j in 0..nu {
        for i in 0..nu {
            let z = &a[(i, j)];
            if (i != j && !zero(z)) || (i == j && z.im != R::ZERO) {
                return None;
            }
        }
    }
    let mut roots: Vec<(R, usize)> = (0..nu).map(|i| (a[(i, i)].re, i)).collect();
    roots.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    Some(roots)
}

/// The positive roots and amplitudes of the Hermitian `A` (and `B`).
#[allow(clippy::type_complexity)]
fn solve<R: MolecularReal>(
    a: &Matrix<R>,
    b: &Matrix<R>,
    tda: bool,
) -> Result<(Vec<R>, Matrix<R>, Matrix<R>)> {
    let nu = a.nrows();
    // Independent transitions (`A` diagonal, `B` zero) are their own roots: no eigensolve, which
    // on the thousands of transitions of a k mesh dominated a dielectric tensor.
    if let Some(roots) = diagonal_roots(a, b) {
        let mut energies = vec![];
        let mut x = Matrix::<R>::zeros(nu, nu);
        for (r, &(d, i)) in roots
            .iter()
            .filter(|(d, _)| tda || *d > R::ZERO)
            .enumerate()
        {
            // The Casida form returns `sqrt(d)^2` and an amplitude of `sqrt(d) / sqrt(that)`.
            let (energy, amplitude) = if tda {
                (d, R::ONE)
            } else {
                let s = d.root();
                (s * s, s * (R::ONE / (s * s).root()))
            };
            x[(i, r)] = Complex::new(amplitude, R::ZERO);
            energies.push(energy);
        }
        return Ok((energies, x, Matrix::<R>::zeros(nu, nu)));
    }
    if tda {
        let (values, vectors) = eigen(a.clone())?;
        return Ok((values, vectors, Matrix::<R>::zeros(nu, nu)));
    }
    // M = [[A, B], [B*, A*]] = L L^+; L^+ Sigma L u = w u.
    let mut big = Matrix::<R>::zeros(2 * nu, 2 * nu);
    for i in 0..nu {
        for j in 0..nu {
            big[(i, j)] = a[(i, j)];
            big[(i, nu + j)] = b[(i, j)];
            big[(nu + i, j)] = b[(i, j)].conj();
            big[(nu + i, nu + j)] = a[(i, j)].conj();
        }
    }
    let cholesky = big.cholesky().ok_or_else(|| {
        invalid("the response matrix is not positive definite (an unstable reference or a triplet instability): use approximation='tda'")
    })?;
    let l = cholesky.l();
    let mut sigma_l = l.clone();
    for i in nu..2 * nu {
        for j in 0..2 * nu {
            sigma_l[(i, j)] = -sigma_l[(i, j)];
        }
    }
    let h = hermitize(&(l.adjoint() * &sigma_l));
    let (values, vectors) = eigen(h)?;
    let mut energies = vec![];
    let mut x = Matrix::<R>::zeros(nu, nu);
    let mut y = Matrix::<R>::zeros(nu, nu);
    for (idx, v) in values.iter().enumerate() {
        if *v <= R::ZERO {
            continue;
        }
        let r = energies.len();
        if r >= nu {
            break;
        }
        let u = vectors.column(idx);
        let full = &sigma_l * u;
        let scale = Complex::new(R::ONE / v.root(), R::ZERO);
        for i in 0..nu {
            x[(i, r)] = full[i] * scale;
            y[(i, r)] = full[nu + i] * scale;
        }
        energies.push(*v);
    }
    Ok((energies, x, y))
}

impl Response {
    /// `epsilon_ab(z)` at the complex frequencies `energy + i damping` (Hartree): the poles with
    /// `epsilon = delta + (8 pi / V) sum_n Re(T^a T^b*) / (w_n (w_n^2 - z^2))`.
    pub fn tensor(&self, energy: f64, damping: f64) -> [[Complex<f64>; 3]; 3] {
        let z = Complex::new(energy, damping);
        let mut out = [[Complex::new(0., 0.); 3]; 3];
        for a in 0..3 {
            out[a][a] = Complex::new(1., 0.);
        }
        for root in &self.roots {
            let w = root.energy;
            let denominator = Complex::new(w * w, 0.) - z * z;
            for a in 0..3 {
                for b in 0..3 {
                    let t = (root.moment[a] * root.moment[b].conj()).re;
                    out[a][b] += Complex::new(8. * PI * t / (self.volume * w), 0.) / denominator;
                }
            }
        }
        out
    }

    /// `e . epsilon . e` along the unit vector `direction` (`None`: the isotropic average, the
    /// trace over three) of a tensor.
    pub fn along(tensor: &[[Complex<f64>; 3]; 3], direction: Option<[f64; 3]>) -> Complex<f64> {
        match direction {
            None => (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.,
            Some(e) => {
                let norm = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
                let mut sum = Complex::new(0., 0.);
                for a in 0..3 {
                    for b in 0..3 {
                        sum += tensor[a][b] * (e[a] * e[b] / (norm * norm));
                    }
                }
                sum
            }
        }
    }

    /// The static tensor `epsilon(0)`.
    pub fn static_tensor(&self) -> [[f64; 3]; 3] {
        let t = self.tensor(0., 0.);
        std::array::from_fn(|a| std::array::from_fn(|b| t[a][b].re))
    }

    /// `2 sum_n |T^a_n|^2 / w_n` per direction: the f-sum of the response in the basis (the electron
    /// count of the cell for a complete basis and the full response of the Kohn-Sham system).
    pub fn f_sum(&self) -> [f64; 3] {
        std::array::from_fn(|a| {
            self.roots
                .iter()
                .map(|r| 2. * r.moment[a].norm_sqr() / r.energy)
                .sum()
        })
    }
}
