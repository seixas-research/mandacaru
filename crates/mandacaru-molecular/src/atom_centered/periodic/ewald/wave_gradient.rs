//! The motion of the Hartree map of a density with a Bloch phase ([`super::wave`]): the field
//! contraction of the force and the strain derivative of the map for the true-k density fit, the
//! complex analogues of `fields_contract_many` and `virial_cross_many` of [`super::batch`].
//!
//! The map of a complex density `rho = x + i z` of wave vector `q` is the lattice sum of the
//! atoms' shares with the phase `e^{i q.T}` of each image plus the Gaussian model summed over
//! `K = G + q`; its field at a point is the gradient of that potential. The contraction with the
//! complex weights `w_P(g)` of the densities `rho_P` is `Re sum_P conj(w_P(g)) grad V[rho_P](g)`.
//! The weights meet the radial potentials of the real and the imaginary parts of the density with
//! the phase of the image, `pc (zr X + zi Z) + ps (zi X - zr Z)` (`X`, `Z` the radial potentials
//! of the real and the imaginary rows, `pc`, `ps` the cosine and sine of the image phase), so one
//! scalar product of length twice the number of densities serves every harmonic and node.
use super::super::grid::PeriodicGrid;
use super::{
    batch::{dot, orders, BLOCK},
    wave::Wave,
    Electrostatics,
};
use crate::atom_centered::{
    angular::{count, harmonics_with_gradient},
    hartree::{place, Place},
};
use mandacaru_math::{gemm::real_product, smearing::Erfc};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Complex densities as `(re, im)` planes of `densities x points`.
pub type Planes<'a, R> = (&'a DMatrix<R>, &'a DMatrix<R>);

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// `sum_P Re[conj(w_P(g)) grad_r V_a[rho_P](g)]` for every atom `a` and point `g`: the
    /// field of the Hartree map of the wave vector of `wave` (the gradient of the potential of
    /// the atom's share of a density, its images with their phases and its part of the reciprocal
    /// model included).
    pub fn fields_contract_wave(
        &self,
        grid: &PeriodicGrid,
        wave: &Wave<R>,
        rho: Planes<R>,
        weights: Planes<R>,
    ) -> Vec<Vec<[R; 3]>> {
        self.contract_wave(grid, wave, rho, weights, (true, false)).0
    }

    /// [`Self::fields_contract_wave`] and the real-space strain derivative of the same contraction,
    /// as asked for in `want` (field, virial): `sum 1/2 field_i (delta_j - o_j)` over the near
    /// images.
    fn contract_wave(
        &self,
        grid: &PeriodicGrid,
        wave: &Wave<R>,
        rho: Planes<R>,
        weights: Planes<R>,
        want: (bool, bool),
    ) -> (Vec<Vec<[R; 3]>>, [[R; 3]; 3]) {
        let half = R::constant(0.5);
        let (rre, rim) = rho;
        let (zre, zim) = weights;
        let (np, n) = rre.shape();
        let near = self.near_all(grid);
        let (lmax, ng) = (self.lmax, wave.kvec.len());
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let l_of = orders(nlm);
        let mut vir = [[R::ZERO; 3]; 3];
        let mut field = vec![vec![[R::ZERO; 3]; n]; if want.0 { atoms } else { 0 }];
        let batch = self.batch_of(n, 2 * np).div_ceil(2).max(1);
        for p0 in (0..np).step_by(batch) {
            let nb = batch.min(np - p0);
            let nb2 = 2 * nb;
            // The real rows then the imaginary rows of the batch.
            let stacked = DMatrix::<R>::from_fn(nb2, n, |b, g| {
                if b < nb {
                    rre[(p0 + b, g)]
                } else {
                    rim[(p0 + b - nb, g)]
                }
            });
            let packed = self.pack(grid, &stacked, 0, nb2);
            // The model density's Fourier coefficients of each atom, per density.
            let mut par = vec![DMatrix::<R>::zeros(nb, ng); atoms];
            let mut pai = par.clone();
            for b in (0..nb).filter(|_| want.0) {
                for ig in 0..ng {
                    for a in 0..atoms {
                        let (pc, ps) = wave.phase[ig * atoms + a];
                        let (mut xr, mut xi) = (R::ZERO, R::ZERO);
                        for lm in 0..nmodel {
                            let m = wave.model[ig * nmodel + lm];
                            let (qr, qi) = (packed.moments[b][a][lm], packed.moments[nb + b][a][lm]);
                            let (ur, ui) = match l_of[lm] % 4 {
                                0 => (qr, qi),
                                1 => (qi, -qr),
                                2 => (-qr, -qi),
                                _ => (-qi, qr),
                            };
                            xr += m * ur;
                            xi += m * ui;
                        }
                        par[a][(b, ig)] = xr * pc - xi * ps;
                        pai[a][(b, ig)] = xr * ps + xi * pc;
                    }
                }
            }
            for first in (0..n).step_by(BLOCK) {
                let width = BLOCK.min(n - first);
                let (ec, es) = if want.0 {
                    self.wave_phases(wave, first, width)
                } else {
                    (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0))
                };
                // The reciprocal part: `-sum_K K Im[Y e^{iKr}]` with `Y = sum_P conj(w_P) C_P(K)`.
                let mut recip = vec![vec![[R::ZERO; 3]; width]; atoms];
                if want.0 {
                    let zr_t = DMatrix::<R>::from_fn(width, nb, |i, b| zre[(p0 + b, first + i)]);
                    let zi_t = DMatrix::<R>::from_fn(width, nb, |i, b| zim[(p0 + b, first + i)]);
                    for a in 0..atoms {
                        let yr = real_product(&zr_t, &par[a]) + real_product(&zi_t, &pai[a]);
                        let yi = real_product(&zr_t, &pai[a]) - real_product(&zi_t, &par[a]);
                        for i in 0..width {
                            for (ig, (_, k)) in wave.kvec.iter().enumerate() {
                                let amount = -(yr[(i, ig)] * es[(ig, i)] + yi[(i, ig)] * ec[(ig, i)]);
                                for c in 0..3 {
                                    recip[a][i][c] += amount * R::constant(k[c]);
                                }
                            }
                        }
                    }
                }
                type Row<R> = (Vec<[R; 3]>, [[R; 3]; 3]);
                let rows: Vec<Row<R>> = (0..width)
                    .into_par_iter()
                    .map_init(
                        || {
                            (
                                vec![R::ZERO; nlm],
                                [vec![R::ZERO; nlm], vec![R::ZERO; nlm], vec![R::ZERO; nlm]],
                                vec![R::ZERO; nb2],
                            )
                        },
                        |(y, dy, wc), i| {
                            let g = first + i;
                            let mut total = vec![[R::ZERO; 3]; atoms];
                            let mut acc = [[R::ZERO; 3]; 3];
                            let centre = grid.rules[grid.owner[g] as usize].center;
                            let o: [f64; 3] =
                                std::array::from_fn(|k| grid.points[g][k] - centre[k]);
                            let zr_column = zre.column(g);
                            let zi_column = zim.column(g);
                            let zr = &zr_column.as_slice()[p0..p0 + nb];
                            let zi = &zi_column.as_slice()[p0..p0 + nb];
                            for (e, &(a, delta)) in near[g].iter().enumerate() {
                                let (pc, ps) = wave.near_phase[g][e];
                                for b in 0..nb {
                                    wc[b] = pc * zr[b] + ps * zi[b];
                                    wc[nb + b] = pc * zi[b] - ps * zr[b];
                                }
                                let wcol = &wc[..];
                                let a = a as usize;
                                let rule = &grid.rules[a];
                                let nr = rule.radial.len();
                                let d = (delta[0] * delta[0]
                                    + delta[1] * delta[1]
                                    + delta[2] * delta[2])
                                    .sqrt();
                                let u = delta.map(|c| R::constant(c / d.max(1e-30)));
                                harmonics_with_gradient(lmax, u, y, dy);
                                let dd = R::constant(d.max(1e-30));
                                let rows = &packed.pot[a];
                                let (mut s_acc, mut v_acc) = (R::ZERO, [R::ZERO; 3]);
                                let site = place(&packed.nodes[a], &rule.radial.r, d);
                                for lm in 0..nlm {
                                    let l = l_of[lm];
                                    let (value, slope) = match site {
                                        Place::Inside(ratio) => {
                                            let at = lm * nr * nb2;
                                            let f = dot(wcol, &rows[at..at + nb2]) * ratio.powi(l);
                                            (
                                                f,
                                                if l == 0 {
                                                    R::ZERO
                                                } else {
                                                    f * R::constant(l as f64) / dd
                                                },
                                            )
                                        }
                                        Place::Outside(ratio) => {
                                            let at = (lm * nr + nr - 1) * nb2;
                                            let f =
                                                dot(wcol, &rows[at..at + nb2]) * ratio.powi(l + 1);
                                            (f, -(f * R::constant((l + 1) as f64)) / dd)
                                        }
                                        Place::Between(k0, c) => {
                                            let interval = rule
                                                .radial
                                                .r
                                                .partition_point(|&v| v <= d)
                                                .saturating_sub(1)
                                                .min(nr - 2);
                                            let (_, _, s) = crate::atom_centered::hartree::hermite(
                                                &packed.nodes[a],
                                                interval,
                                                dd,
                                                true,
                                            );
                                            let (mut value, mut slope) = (R::ZERO, R::ZERO);
                                            for j in 0..6 {
                                                let at = (lm * nr + k0 + j) * nb2;
                                                let cj = dot(wcol, &rows[at..at + nb2]);
                                                value += c[j] * cj;
                                                slope += s[j] * cj;
                                            }
                                            (value, slope)
                                        }
                                    };
                                    s_acc += slope * y[lm];
                                    for k in 0..3 {
                                        v_acc[k] += value * dy[k][lm];
                                    }
                                }
                                let fld: [R; 3] =
                                    std::array::from_fn(|k| s_acc * u[k] + v_acc[k] / dd);
                                for k in 0..3 {
                                    total[a][k] += fld[k];
                                }
                                if want.1 {
                                    for ci in 0..3 {
                                        for cj in 0..3 {
                                            acc[ci][cj] +=
                                                half * fld[ci] * R::constant(delta[cj] - o[cj]);
                                        }
                                    }
                                }
                            }
                            (total, acc)
                        },
                    )
                    .collect();
                for (i, (row, acc)) in rows.iter().enumerate() {
                    if want.0 {
                        for a in 0..atoms {
                            for k in 0..3 {
                                field[a][first + i][k] += row[a][k] + recip[a][i][k];
                            }
                        }
                    }
                    for ci in 0..3 {
                        for cj in 0..3 {
                            vir[ci][cj] += acc[ci][cj];
                        }
                    }
                }
            }
        }
        (field, vir)
    }

    /// The strain derivative of the cross term of two sets of complex densities of one wave
    /// vector: `sum_P d/d eps Re (x_P|K y_P)` with `K` the Hartree map of `wave` (the explicit
    /// dependence of the kernel on the strain: the images, the model and its reciprocal vectors
    /// `K = G + q`, which scale with the cell at a fixed fractional `q`). Formed as the mean of
    /// the two orders, like the Gamma-point one.
    pub fn virial_cross_wave(
        &self,
        grid: &PeriodicGrid,
        wave: &Wave<R>,
        x: Planes<R>,
        y: Planes<R>,
    ) -> [[R; 3]; 3] {
        let (np, n) = x.0.shape();
        let (lmax, ng) = (self.lmax, wave.kvec.len());
        let (nlm, nmodel) = (count(lmax), count(self.lmodel));
        let atoms = grid.rules.len();
        let half = R::constant(0.5);
        let l_of = orders(nlm);
        let mut vir = [[R::ZERO; 3]; 3];
        // The real-space part, both orders.
        let weighted = |m: Planes<R>| {
            (
                DMatrix::<R>::from_fn(np, n, |p, g| R::constant(grid.weight[g]) * m.0[(p, g)]),
                DMatrix::<R>::from_fn(np, n, |p, g| R::constant(grid.weight[g]) * m.1[(p, g)]),
            )
        };
        let (wx, wy) = (weighted(x), weighted(y));
        for (w, r) in [((&wx.0, &wx.1), y), ((&wy.0, &wy.1), x)] {
            let t = self.contract_wave(grid, wave, r, w, (false, true)).1;
            for i in 0..3 {
                for j in 0..3 {
                    vir[i][j] += t[i][j];
                }
            }
        }
        // The coefficients of the model density and of its strain derivative per `K` and `lm`.
        let log_slope = |g: &[f64; 3]| -> [[f64; 3]; 3] {
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let (_, dln) = super::screening(self.omega, g2);
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    -(if i == j { 1. } else { 0. })
                        + 2. * g[i] * g[j] / g2
                        + g[i] * g[j] / (2. * super::ALPHA)
                        + 2. * g[i] * g[j] * dln
                })
            })
        };
        let mut bco = vec![R::ZERO; ng * nmodel];
        let mut dco = vec![R::ZERO; ng * nmodel * 9];
        let mut yv = vec![R::ZERO; nlm];
        let mut dyv: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; nlm]);
        for (ig, (_, g)) in wave.kvec.iter().enumerate() {
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let norm = g2.sqrt();
            let slope = log_slope(g);
            let unit = g.map(|v| R::constant(v / norm));
            harmonics_with_gradient(lmax, unit, &mut yv, &mut dyv);
            for lm in 0..nmodel {
                let l = l_of[lm];
                let k = 4. * PI * PI.sqrt() / (2f64.powi(l + 1) * super::gamma_half(l as usize))
                    * (-g2 / (4. * super::ALPHA)).exp()
                    * 4.
                    * PI
                    * super::screening(self.omega, g2).0
                    / (self.cell.volume * g2);
                let s = norm.powi(l) * yv[lm].report();
                bco[ig * nmodel + lm] = R::constant(k * s);
                for i in 0..3 {
                    for j in 0..3 {
                        let ds = if l == 0 {
                            0.
                        } else {
                            norm.powi(l - 1)
                                * (l as f64 * g[j] / norm * yv[lm].report() + dyv[j][lm].report())
                        };
                        dco[(ig * nmodel + lm) * 9 + i * 3 + j] =
                            R::constant(k * (s * slope[i][j] - g[i] * ds));
                    }
                }
            }
        }
        type Cx<R> = (R, R);
        // The model density `(B, dB)` of a complex row from its moments (`re`, `im` of the real
        // and the imaginary part), rotated by the atom phases.
        let model_of = |moments: (&[Vec<R>], &[Vec<R>]), ig: usize| -> (Cx<R>, [[Cx<R>; 3]; 3]) {
            let mut b = (R::ZERO, R::ZERO);
            let mut db = [[(R::ZERO, R::ZERO); 3]; 3];
            for a in 0..atoms {
                let (pc, ps) = wave.phase[ig * atoms + a];
                for lm in 0..nmodel {
                    let (cr, ci): (f64, f64) = match l_of[lm] % 4 {
                        0 => (1., 0.),
                        1 => (0., -1.),
                        2 => (-1., 0.),
                        _ => (0., 1.),
                    };
                    let (cr, ci) = (R::constant(cr), R::constant(ci));
                    let (qr, qi) = (moments.0[a][lm], moments.1[a][lm]);
                    // (cr + i ci)(qr + i qi).
                    let (zr, zi) = (cr * qr - ci * qi, cr * qi + ci * qr);
                    let add = |c: R, out: &mut Cx<R>| {
                        let (re, im) = (c * zr, c * zi);
                        out.0 += re * pc - im * ps;
                        out.1 += re * ps + im * pc;
                    };
                    add(bco[ig * nmodel + lm], &mut b);
                    for i in 0..3 {
                        for j in 0..3 {
                            add(dco[(ig * nmodel + lm) * 9 + i * 3 + j], &mut db[i][j]);
                        }
                    }
                }
            }
            (b, db)
        };
        // The sums over the points of `w conj(x) e^{iK.r}` times `1` and the offset `o_j` from
        // the owner atom, per `K` and row of the batch: `[Pc, Ps, Wc_0..2, Ws_0..2]`.
        let sums_of = |m: Planes<R>, p0: usize, nb: usize| -> Vec<DMatrix<R>> {
            let mut sums = vec![DMatrix::<R>::zeros(nb, ng); 8];
            for first in (0..n).step_by(BLOCK) {
                let width = BLOCK.min(n - first);
                let (ec, es) = self.wave_phases(wave, first, width);
                let (ect, est) = (ec.transpose(), es.transpose());
                let wr = DMatrix::<R>::from_fn(nb, width, |b, i| {
                    R::constant(grid.weight[first + i]) * m.0[(p0 + b, first + i)]
                });
                let wi = DMatrix::<R>::from_fn(nb, width, |b, i| {
                    R::constant(grid.weight[first + i]) * m.1[(p0 + b, first + i)]
                });
                // Re and Im of `conj(w x) (cos + i sin)`.
                let pair = |wr: &DMatrix<R>, wi: &DMatrix<R>| {
                    (
                        real_product(wr, &ect) + real_product(wi, &est),
                        real_product(wr, &est) - real_product(wi, &ect),
                    )
                };
                let (c0, s0) = pair(&wr, &wi);
                sums[0] += c0;
                sums[1] += s0;
                for j in 0..3 {
                    let off = |g: usize| {
                        let centre = grid.rules[grid.owner[g] as usize].center;
                        R::constant(grid.points[g][j] - centre[j])
                    };
                    let wro = DMatrix::<R>::from_fn(nb, width, |b, i| wr[(b, i)] * off(first + i));
                    let wio = DMatrix::<R>::from_fn(nb, width, |b, i| wi[(b, i)] * off(first + i));
                    let (cj, sj) = pair(&wro, &wio);
                    sums[2 + j] += cj;
                    sums[5 + j] += sj;
                }
            }
            sums
        };
        let batch = self.batch_of(n, 2 * np).div_ceil(2).max(1);
        for p0 in (0..np).step_by(batch) {
            let nb = batch.min(np - p0);
            let stack = |m: Planes<R>| {
                DMatrix::<R>::from_fn(2 * nb, n, |b, g| {
                    if b < nb {
                        m.0[(p0 + b, g)]
                    } else {
                        m.1[(p0 + b - nb, g)]
                    }
                })
            };
            let (px, py) = (
                self.pack(grid, &stack(x), 0, 2 * nb),
                self.pack(grid, &stack(y), 0, 2 * nb),
            );
            let (sx, sy) = (sums_of(x, p0, nb), sums_of(y, p0, nb));
            for (packed, sums) in [(&py, &sx), (&px, &sy)] {
                let rows: Vec<[[R; 3]; 3]> = (0..nb)
                    .into_par_iter()
                    .map(|b| {
                        let mut out = [[R::ZERO; 3]; 3];
                        for (ig, (_, k)) in wave.kvec.iter().enumerate() {
                            let moments = (&packed.moments[b][..], &packed.moments[nb + b][..]);
                            let (bm, db) = model_of(moments, ig);
                            let (pc, ps) = (sums[0][(b, ig)], sums[1][(b, ig)]);
                            for i in 0..3 {
                                for j in 0..3 {
                                    let (wc, ws) = (sums[2 + j][(b, ig)], sums[5 + j][(b, ig)]);
                                    let (dre, dim) = db[i][j];
                                    out[i][j] += half
                                        * (dre * pc - dim * ps
                                            + R::constant(k[i]) * (bm.0 * ws + bm.1 * wc));
                                }
                            }
                        }
                        out
                    })
                    .collect();
                for r in &rows {
                    for i in 0..3 {
                        for j in 0..3 {
                            vir[i][j] += r[i][j];
                        }
                    }
                }
            }
        }
        vir
    }
}
