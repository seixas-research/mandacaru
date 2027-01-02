//! The first-order response of the Hartree and semilocal exchange-correlation matrices of the
//! atom-centered grid: the exact derivative of the matrices the SCF builds
//! ([`Engine::coulomb`], [`Engine::exchange_correlation`]) along a change of the density matrix,
//! on the same points, weights and multipole map. The Hartree matrix is linear in the density, so
//! its response is the matrix of the changed density; the exchange-correlation response is the
//! second derivative of the point function ([`GridReal::point_hessian`]) applied to the change of
//! the density and of its gradient, both analytic in the orbitals.
use super::engine::Engine;
use crate::invalid;
use mandacaru_math::Result;
use mandacaru_models::{grid_xc::GridReal, noncollinear_gga};
use nalgebra::DMatrix;

/// The packed upper triangle of a symmetric `nv x nv` matrix of the point variables
/// (`up, down, uu, ud, dd`, and for a meta-GGA `tau_up, tau_down`: `nv` = 5 or 7).
fn packed(nv: usize, i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * nv - a * (a + 1) / 2 + b
}

/// The point kernels of one ground-state density on the grid of an engine.
pub struct XcKernel<R: GridReal> {
    gradient: bool,
    meta: bool,
    /// The number of point variables: 5, or 7 with the kinetic densities of a meta-GGA.
    nv: usize,
    /// `[point][nv (nv + 1) / 2]`: the second partials in `(n_up, n_dn, s_uu, s_ud, s_dd[,
    /// tau_up, tau_dn])`.
    second: Vec<R>,
    /// `[point][3]`: `df/ds_uu`, `df/ds_ud`, `df/ds_dd` (gradient functionals only).
    first: Vec<R>,
    /// `[spin * 3 + axis][point]`: the ground-state density gradients (gradient functionals only).
    slopes: Vec<Vec<R>>,
    /// `[spin][point]`: the ground-state spin densities (both spins, equal for a closed shell).
    densities: [Vec<R>; 2],
    /// `[point][nv]`: the first partials in `(n_up, n_dn, s_uu, s_ud, s_dd[, tau_up, tau_dn])`.
    partials: Vec<R>,
    /// `[spin][point]`: the ground-state kinetic densities (a meta-GGA only).
    ground_tau: Vec<Vec<R>>,
    kind: mandacaru_models::Semilocal,
}

/// Point fields of an exchange-correlation term, in the form [`super::gradient::field_gradient`]
/// differentiates: `scalar[s]` the density slope `dE/d rho_s`, `vector[s]` the flux
/// `dE/d grad rho_s` per axis (empty for an LDA) and `energy` the energy per volume the slopes
/// belong to (its weight derivative).
pub struct XcFieldSet<R> {
    pub scalar: [Vec<R>; 2],
    pub vector: [[Vec<R>; 3]; 2],
    /// `dE/d tau_s` of a meta-GGA (empty vectors for none).
    pub kinetic: [Vec<R>; 2],
    pub energy: Vec<R>,
}

fn series_mul<R: GridReal>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [
        a[0] * b[0],
        a[0] * b[1] + a[1] * b[0],
        a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
    ]
}

impl<R: GridReal> Engine<R> {
    /// The Hartree matrix of the density matrix `d` (the matrix of [`Self::coulomb`]); linear in
    /// `d`, so also the response of the Hartree matrix to a change `d` of the density.
    pub fn hartree_matrix(&self, d: &DMatrix<R>) -> Result<DMatrix<R>> {
        let rho = self.density(d);
        let (_, mean) = self.hartree_symmetric(&rho)?;
        Ok(self.matrix_of(&mean))
    }

    /// The exchange-correlation kernel of the functional `functional` (LDA or GGA without exact
    /// exchange or nonlocal correlation) at the AO spin densities `ground` (one standing for two
    /// equal spins, or two).
    pub fn xc_kernel(&self, functional: &str, ground: &[DMatrix<R>]) -> Result<XcKernel<R>> {
        let kind = mandacaru_models::functional(functional)?.semilocal;
        let meta = kind.meta();
        let nv = if meta { 7 } else { 5 };
        let packed_len = nv * (nv + 1) / 2;
        if ground.is_empty() || ground.len() > 2 {
            return Err(invalid("one or two spin densities"));
        }
        let gradient = kind.gradient();
        let n = self.grid.len();
        let spin = |s: usize| if ground.len() == 1 { 0 } else { s };
        let (mut rho, grho_s, mut kinetic, _) =
            self.eval_density_fields(None, ground, gradient, meta, &[]);
        let mut slopes: Vec<Vec<R>> = if gradient {
            (0..6)
                .map(|k| {
                    let (s, a) = (k / 3, k % 3);
                    grho_s[spin(s)][a].clone()
                })
                .collect()
        } else {
            vec![]
        };
        let half = R::constant(0.5);
        if let Some(core) = &self.paw_core {
            for r_s in &mut rho {
                for (val, &rc) in r_s.iter_mut().zip(&core.rho) {
                    *val += half * rc;
                }
            }
            if gradient {
                for s in 0..2 {
                    for a in 0..3 {
                        for (val, &gc) in slopes[s * 3 + a].iter_mut().zip(&core.grho[a]) {
                            *val += half * gc;
                        }
                    }
                }
            }
            if meta {
                for t_s in &mut kinetic {
                    for (val, &tc) in t_s.iter_mut().zip(&core.tau) {
                        *val += half * tc;
                    }
                }
            }
        }
        let relativistic = self
            .paw_core
            .as_ref()
            .is_some_and(|c| c.relativistic_exchange)
            && kind.relativistic_exchange();
        let mut second = vec![R::ZERO; n * packed_len];
        let mut first = vec![R::ZERO; if gradient { 3 * n } else { 0 }];
        let mut first5 = vec![R::ZERO; nv * n];
        for g in 0..n {
            let (up, dn) = (rho[spin(0)][g], rho[spin(1)][g]);
            // The potential gives a point below the weight threshold no contribution, so its
            // kernel has none either.
            if up + dn <= R::WEIGHT_CUTOFF {
                continue;
            }
            let sigma = if gradient {
                let dot = |s: usize, t: usize| -> R {
                    (0..3)
                        .map(|a| slopes[s * 3 + a][g] * slopes[t * 3 + a][g])
                        .sum()
                };
                [dot(0, 0), dot(0, 1), dot(1, 1)]
            } else {
                [R::ZERO; 3]
            };
            let row = &mut second[g * packed_len..(g + 1) * packed_len];
            if meta {
                let (tu, td) = (kinetic[spin(0)][g], kinetic[spin(1)][g]);
                let (_, partials, hessian) = R::point_hessian_meta(
                    [up, dn, sigma[0], sigma[1], sigma[2], tu, td],
                    relativistic,
                )?;
                for i in 0..7 {
                    for j in i..7 {
                        row[packed(7, i, j)] = hessian[i][j];
                    }
                }
                first[g * 3..g * 3 + 3].copy_from_slice(&partials[2..5]);
                first5[g * 7..g * 7 + 7].copy_from_slice(&partials);
            } else {
                let (_, partials, hessian) =
                    R::point_hessian(kind, [up, dn, sigma[0], sigma[1], sigma[2]], relativistic)?;
                first5[g * 5..g * 5 + 5].copy_from_slice(&partials);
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
        Ok(XcKernel {
            gradient,
            meta,
            nv,
            second,
            first,
            slopes,
            densities: [rho[spin(0)].clone(), rho[spin(1)].clone()],
            partials: first5,
            ground_tau: if meta {
                vec![kinetic[spin(0)].clone(), kinetic[spin(1)].clone()]
            } else {
                vec![]
            },
            kind,
        })
    }
}

impl<R: GridReal> XcKernel<R> {
    /// The first-order change of the exchange-correlation potential matrices (AO basis, one per
    /// spin) under the changes `change` of the two spin densities (AO basis, symmetric).
    pub fn apply(&self, engine: &Engine<R>, change: [&DMatrix<R>; 2]) -> Result<[DMatrix<R>; 2]> {
        let n = engine.grid.len();
        let nv = self.nv;
        let packed_len = nv * (nv + 1) / 2;
        if self.second.len() != n * packed_len {
            return Err(invalid("the kernel and the grid disagree in size"));
        }
        let two = R::constant(2.);
        let change_owned = [change[0].clone(), change[1].clone()];
        let (dn, dslope_s, dtau, _) =
            engine.eval_density_fields(None, &change_owned, self.gradient, self.meta, &[]);
        let dslope: Vec<Vec<R>> = if self.gradient {
            (0..6).map(|k| dslope_s[k / 3][k % 3].clone()).collect()
        } else {
            vec![]
        };
        let mut kinetic = vec![vec![R::ZERO; n]; 2];
        let mut scalar = vec![vec![R::ZERO; n]; 2];
        let mut vector: Vec<[Vec<R>; 3]> = (0..2)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
            .collect();
        for g in 0..n {
            let h = &self.second[g * packed_len..(g + 1) * packed_len];
            let mut dx = [R::ZERO; 7];
            dx[0] = dn[0][g];
            dx[1] = dn[1][g];
            if self.meta {
                dx[5] = dtau[0][g];
                dx[6] = dtau[1][g];
            }
            if self.gradient {
                for a in 0..3 {
                    let (u, d) = (self.slopes[a][g], self.slopes[3 + a][g]);
                    let (du, dd) = (dslope[a][g], dslope[3 + a][g]);
                    dx[2] += two * u * du;
                    dx[3] += u * dd + d * du;
                    dx[4] += two * d * dd;
                }
            }
            let response: [R; 7] = std::array::from_fn(|i| {
                if i < nv {
                    (0..nv).map(|j| h[packed(nv, i, j)] * dx[j]).sum()
                } else {
                    R::ZERO
                }
            });
            scalar[0][g] = response[0];
            scalar[1][g] = response[1];
            if self.meta {
                kinetic[0][g] = response[5];
                kinetic[1][g] = response[6];
            }
            if self.gradient {
                let f = &self.first[g * 3..g * 3 + 3];
                for a in 0..3 {
                    let (u, d) = (self.slopes[a][g], self.slopes[3 + a][g]);
                    let (du, dd) = (dslope[a][g], dslope[3 + a][g]);
                    vector[0][a][g] =
                        two * response[2] * u + two * f[0] * du + response[3] * d + f[1] * dd;
                    vector[1][a][g] =
                        two * response[4] * d + two * f[2] * dd + response[3] * u + f[1] * du;
                }
            }
        }
        let sc: Vec<Option<&[R]>> = (0..2).map(|s| Some(scalar[s].as_slice())).collect();
        let vc: Vec<Option<[&[R]; 3]>> = (0..2)
            .map(|s| {
                self.gradient.then(|| {
                    [
                        vector[s][0].as_slice(),
                        vector[s][1].as_slice(),
                        vector[s][2].as_slice(),
                    ]
                })
            })
            .collect();
        let kc: Vec<Option<&[R]>> = (0..2)
            .map(|s| self.meta.then_some(kinetic[s].as_slice()))
            .collect();
        let (mut mats, _) =
            engine.accumulate_weighted_matrices(None, &engine.grid.weight, &sc, &vc, &kc, &[]);
        let second = mats.pop().expect("spin 1");
        let first = mats.pop().expect("spin 0");
        Ok([first, second])
    }

    /// Whether this kernel is a meta-GGA (carrying `v_tau` partials and spin densities).
    pub fn is_meta(&self) -> bool {
        self.meta
    }

    /// The antisymmetric meta-GGA paramagnetic current-density AO Fock matrix for one spin
    /// channel `spin` (`0` or `1`) and antisymmetric AO transition matrix
    /// `anti_ao = L (C_o y C_v^T - C_v y^T C_o^T) L^T`:
    /// `<i| L^T F_ao L |a> = -2 int (v_tau,s / n_s) j^{ia} . J[y] dr`.
    pub fn current_apply(
        &self,
        engine: &Engine<R>,
        spin: usize,
        anti_ao: &DMatrix<R>,
    ) -> Option<DMatrix<R>> {
        if !self.meta {
            return None;
        }
        let n = engine.grid.len();
        let half = R::constant(0.5);
        let (_, _, _, cur_vec) =
            engine.eval_density_fields(None, &[], false, false, std::slice::from_ref(anti_ao));
        let cur = &cur_vec[0];
        let mut cur_field: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
        for g in 0..n {
            let rho_s = self.densities[spin][g];
            if rho_s <= R::WEIGHT_CUTOFF {
                continue;
            }
            let v_tau = self.partials[g * 7 + 5 + spin];
            let scale = -(v_tau / rho_s) * half;
            for axis in 0..3 {
                // `(A phi) . dphi = -2 J`, so `-0.5 * (v_tau / rho_s) * ((A phi) . dphi)` matches `scale * j_val`.
                cur_field[axis][g] = scale * cur[axis][g];
            }
        }
        let (_, mut mats) = engine.accumulate_weighted_matrices(
            None,
            &engine.grid.weight,
            &[],
            &[],
            &[],
            &[Some([
                cur_field[0].as_slice(),
                cur_field[1].as_slice(),
                cur_field[2].as_slice(),
            ])],
        );
        // `accumulate_weighted_matrices` returns `M - M^T`; negate for `M^T - M`.
        Some(-mats.pop().expect("current matrix"))
    }
}

impl<R: GridReal> XcKernel<R> {
    fn density_functional(&self) -> Result<()> {
        if self.partials.is_empty() {
            return Err(invalid(
                "the point fields of the exchange-correlation kernel are not available",
            ));
        }
        Ok(())
    }

    fn empty_fields(&self, n: usize) -> XcFieldSet<R> {
        let size = if self.gradient { n } else { 0 };
        XcFieldSet {
            scalar: [vec![R::ZERO; n], vec![R::ZERO; n]],
            vector: std::array::from_fn(|_| std::array::from_fn(|_| vec![R::ZERO; size])),
            kinetic: if self.meta {
                [vec![R::ZERO; n], vec![R::ZERO; n]]
            } else {
                [vec![], vec![]]
            },
            energy: vec![R::ZERO; n],
        }
    }

    /// The fields (slopes of the energy) of the ground state itself; `energy` is not carried.
    pub fn ground_fields(&self, engine: &Engine<R>) -> Result<XcFieldSet<R>> {
        self.density_functional()?;
        let n = engine.grid.len();
        let mut out = self.empty_fields(n);
        let two = R::constant(2.);
        for g in 0..n {
            if self.densities[0][g] + self.densities[1][g] <= R::WEIGHT_CUTOFF {
                continue;
            }
            let p = &self.partials[g * self.nv..(g + 1) * self.nv];
            out.scalar[0][g] = p[0];
            out.scalar[1][g] = p[1];
            if self.meta {
                out.kinetic[0][g] = p[5];
                out.kinetic[1][g] = p[6];
            }
            if self.gradient {
                for a in 0..3 {
                    let (u, d) = (self.slopes[a][g], self.slopes[3 + a][g]);
                    out.vector[0][a][g] = two * p[2] * u + p[3] * d;
                    out.vector[1][a][g] = two * p[4] * d + p[3] * u;
                }
            }
        }
        Ok(out)
    }

    /// The first derivative of the fields (and of the energy per volume) along the change
    /// `change` of the two spin densities (AO basis): the kernel's action at the points.
    pub fn first_fields(
        &self,
        engine: &Engine<R>,
        change: [&DMatrix<R>; 2],
    ) -> Result<XcFieldSet<R>> {
        self.density_functional()?;
        let n = engine.grid.len();
        let two = R::constant(2.);
        let (drho, dslope) =
            engine.channel_fields(&[change[0].clone(), change[1].clone()], self.gradient);
        let nv = self.nv;
        let packed_len = nv * (nv + 1) / 2;
        let dtau: Vec<Vec<R>> = if self.meta {
            change.iter().map(|d| engine.kinetic_density(d)).collect()
        } else {
            vec![]
        };
        let mut out = self.empty_fields(n);
        for g in 0..n {
            if self.densities[0][g] + self.densities[1][g] <= R::WEIGHT_CUTOFF {
                continue;
            }
            let h = &self.second[g * packed_len..(g + 1) * packed_len];
            let mut dx = [R::ZERO; 7];
            dx[0] = drho[0][g];
            dx[1] = drho[1][g];
            if self.meta {
                dx[5] = dtau[0][g];
                dx[6] = dtau[1][g];
            }
            if self.gradient {
                for a in 0..3 {
                    let (u, d) = (self.slopes[a][g], self.slopes[3 + a][g]);
                    let (du, dd) = (dslope[0][a][g], dslope[1][a][g]);
                    dx[2] += two * u * du;
                    dx[3] += u * dd + d * du;
                    dx[4] += two * d * dd;
                }
            }
            let response: [R; 7] = std::array::from_fn(|i| {
                if i < nv {
                    (0..nv).map(|j| h[packed(nv, i, j)] * dx[j]).sum()
                } else {
                    R::ZERO
                }
            });
            out.scalar[0][g] = response[0];
            out.scalar[1][g] = response[1];
            if self.meta {
                out.kinetic[0][g] = response[5];
                out.kinetic[1][g] = response[6];
            }
            let p = &self.partials[g * nv..(g + 1) * nv];
            out.energy[g] = (0..nv).map(|i| p[i] * dx[i]).sum();
            if self.gradient {
                let f = &self.first[g * 3..g * 3 + 3];
                for a in 0..3 {
                    let (u, d) = (self.slopes[a][g], self.slopes[3 + a][g]);
                    let (du, dd) = (dslope[0][a][g], dslope[1][a][g]);
                    out.vector[0][a][g] =
                        two * response[2] * u + two * f[0] * du + response[3] * d + f[1] * dd;
                    out.vector[1][a][g] =
                        two * response[4] * d + two * f[2] * dd + response[3] * u + f[1] * du;
                }
            }
        }
        Ok(out)
    }

    /// The second derivative along `change` of the fields and of the energy per volume
    /// (`d^2/dt^2` at `t = 0` of the fields of `D + t change`): the third-order kernel at the
    /// points, from the point function on series to second order.
    pub fn second_fields(
        &self,
        engine: &Engine<R>,
        change: [&DMatrix<R>; 2],
    ) -> Result<XcFieldSet<R>> {
        self.density_functional()?;
        let n = engine.grid.len();
        let two = R::constant(2.);
        let (drho, dslope) =
            engine.channel_fields(&[change[0].clone(), change[1].clone()], self.gradient);
        // The kinetic densities of the ground state and of the change (a meta-GGA only).
        let (engine_tau, dtau): (Vec<Vec<R>>, Vec<Vec<R>>) = if self.meta {
            (
                self.ground_tau.clone(),
                change.iter().map(|d| engine.kinetic_density(d)).collect(),
            )
        } else {
            (vec![], vec![])
        };
        let mut out = self.empty_fields(n);
        for g in 0..n {
            if self.densities[0][g] + self.densities[1][g] <= R::WEIGHT_CUTOFF {
                continue;
            }
            let mut sigma = [[R::ZERO; 3]; 3];
            if self.gradient {
                for a in 0..3 {
                    let u = [self.slopes[a][g], dslope[0][a][g], R::ZERO];
                    let d = [self.slopes[3 + a][g], dslope[1][a][g], R::ZERO];
                    for (s, pair) in [(0, (u, u)), (1, (u, d)), (2, (d, d))] {
                        let product = series_mul(pair.0, pair.1);
                        for k in 0..3 {
                            sigma[s][k] += product[k];
                        }
                    }
                }
            }
            let (energy, p): (R, Vec<[R; 3]>) = if self.meta {
                let tau = [
                    [engine_tau[0][g], dtau[0][g], R::ZERO],
                    [engine_tau[1][g], dtau[1][g], R::ZERO],
                ];
                let series = [
                    [self.densities[0][g], drho[0][g], R::ZERO],
                    [self.densities[1][g], drho[1][g], R::ZERO],
                    sigma[0],
                    sigma[1],
                    sigma[2],
                    tau[0],
                    tau[1],
                ];
                let p = R::point_curve_meta(series, false)?;
                // The second coefficient of the energy along the curve: its slopes against the
                // second coefficients of the arguments plus half the curvature against the first.
                let nv = self.nv;
                let h = &self.second[g * nv * (nv + 1) / 2..(g + 1) * nv * (nv + 1) / 2];
                let slopes = &self.partials[g * nv..(g + 1) * nv];
                let mut value = R::ZERO;
                for i in 0..nv {
                    value += slopes[i] * series[i][2];
                    for j in 0..nv {
                        value +=
                            R::constant(0.5) * h[packed(nv, i, j)] * series[i][1] * series[j][1];
                    }
                }
                (two * value, p.to_vec())
            } else {
                let (value, p) = R::point_curve(
                    self.kind,
                    [
                        [self.densities[0][g], drho[0][g], R::ZERO],
                        [self.densities[1][g], drho[1][g], R::ZERO],
                        sigma[0],
                        sigma[1],
                        sigma[2],
                    ],
                    false,
                )?;
                (two * value[2], p.to_vec())
            };
            out.energy[g] = energy;
            out.scalar[0][g] = two * p[0][2];
            out.scalar[1][g] = two * p[1][2];
            if self.meta {
                out.kinetic[0][g] = two * p[5][2];
                out.kinetic[1][g] = two * p[6][2];
            }
            if self.gradient {
                let coefficient = |f: [R; 3], x: R, dx: R| f[2] * x + f[1] * dx;
                for a in 0..3 {
                    let (u, d) = (self.slopes[a][g], self.slopes[3 + a][g]);
                    let (du, dd) = (dslope[0][a][g], dslope[1][a][g]);
                    out.vector[0][a][g] =
                        two * (two * coefficient(p[2], u, du) + coefficient(p[3], d, dd));
                    out.vector[1][a][g] =
                        two * (two * coefficient(p[4], d, dd) + coefficient(p[3], u, du));
                }
            }
        }
        Ok(out)
    }
}

impl<R: GridReal> Engine<R> {
    /// The matrices (AO basis, one per spin) of point fields `scalar` and `vector` as the SCF
    /// assembles its potential matrices: the density slope against the products of two
    /// functions, the flux against the product of a function and a gradient.
    pub fn matrices_of_fields(&self, fields: &XcFieldSet<R>) -> [DMatrix<R>; 2] {
        let sc: Vec<Option<&[R]>> = (0..2).map(|s| Some(fields.scalar[s].as_slice())).collect();
        let vc: Vec<Option<[&[R]; 3]>> = (0..2)
            .map(|s| {
                (!fields.vector[s][0].is_empty()).then(|| {
                    [
                        fields.vector[s][0].as_slice(),
                        fields.vector[s][1].as_slice(),
                        fields.vector[s][2].as_slice(),
                    ]
                })
            })
            .collect();
        let kc: Vec<Option<&[R]>> = (0..2)
            .map(|s| (!fields.kinetic[s].is_empty()).then_some(fields.kinetic[s].as_slice()))
            .collect();
        let (mut mats, _) =
            self.accumulate_weighted_matrices(None, &self.grid.weight, &sc, &vc, &kc, &[]);
        let second = mats.pop().expect("spin 1");
        let first = mats.pop().expect("spin 0");
        [first, second]
    }
}

/// The kernel of the noncollinear (spinor) semilocal functional at the four Pauli-channel
/// densities of a reference: per point the reduction's fields and the tape of its Hessian calls,
/// so that [`SpinorXcKernel::apply`] is the exact derivative of the potential matrices of
/// [`Engine::spinor_exchange_correlation`] (LDA and GGA reductions).
pub struct SpinorXcKernel<R: GridReal> {
    pub(super) point: noncollinear_gga::Semilocal,
    pub(super) gradient: bool,
    /// The fields and the Hessian tape at each point (`None` below the weight threshold).
    pub(super) points: Vec<Option<(noncollinear_gga::Fields<R>, Vec<R>)>>,
}

impl<R: GridReal> Engine<R> {
    /// The kernel of the semilocal functional `functional` (LDA or GGA) at the AO-frame Pauli
    /// channel matrices `ao` (`n, m_x, m_y, m_z`).
    pub fn spinor_xc_kernel(
        &self,
        functional: &str,
        ao: &[DMatrix<R>],
    ) -> Result<SpinorXcKernel<R>> {
        let kind = mandacaru_models::functional(functional)?.semilocal;
        if kind.meta() || ao.len() != 4 {
            return Err(invalid(
                "the atom-centered spinor kernel is defined for LDA and GGA with four channels",
            ));
        }
        let gradient = kind.gradient();
        let n = self.grid.len();
        let (mut rho, mut slope) = self.channel_fields(ao, gradient);
        if let Some(core) = &self.paw_core {
            for (val, &rc) in rho[0].iter_mut().zip(&core.rho) {
                *val += rc;
            }
            if gradient {
                for i in 0..3 {
                    for (val, &gc) in slope[0][i].iter_mut().zip(&core.grho[i]) {
                        *val += gc;
                    }
                }
            }
        }
        let relativistic = self
            .paw_core
            .as_ref()
            .is_some_and(|c| c.relativistic_exchange)
            && kind.relativistic_exchange();
        let point = noncollinear_gga::Semilocal::new(functional, relativistic)?;
        let points = (0..n)
            .map(|g| {
                if rho[0][g] <= R::WEIGHT_CUTOFF {
                    return Ok(None);
                }
                let fields = fields_at(&rho, &slope, gradient, g);
                let tape = R::noncollinear_record(&point, &fields)?;
                Ok(Some((fields, tape)))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SpinorXcKernel {
            point,
            gradient,
            points,
        })
    }

    /// The densities and (for a gradient functional) density gradients of AO matrices (streamed).
    #[allow(clippy::type_complexity)]
    pub(super) fn channel_fields(
        &self,
        ao: &[DMatrix<R>],
        gradient: bool,
    ) -> (Vec<Vec<R>>, Vec<[Vec<R>; 3]>) {
        let (rho, slope, _, _) = self.eval_density_fields(None, ao, gradient, false, &[]);
        (rho, slope)
    }
}

pub(super) fn fields_at<R: GridReal>(
    rho: &[Vec<R>],
    slope: &[[Vec<R>; 3]],
    gradient: bool,
    g: usize,
) -> noncollinear_gga::Fields<R> {
    let mut fields = noncollinear_gga::Fields {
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
    fields
}

impl<R: GridReal> SpinorXcKernel<R> {
    /// The change of the four channel potential matrices (AO frame) under the changes `change`
    /// of the four AO channel matrices (real, symmetric).
    pub fn apply(&self, engine: &Engine<R>, change: &[DMatrix<R>]) -> Result<Vec<DMatrix<R>>> {
        let n = engine.grid.len();
        if self.points.len() != n || change.len() != 4 {
            return Err(invalid("the kernel and the grid disagree in size"));
        }
        let (drho, dslope) = engine.channel_fields(change, self.gradient);
        let mut potential = vec![vec![R::ZERO; n]; 4];
        let mut flux: Vec<[Vec<R>; 3]> = (0..4)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; if self.gradient { n } else { 0 }]))
            .collect();
        for (g, entry) in self.points.iter().enumerate() {
            let Some((fields, tape)) = entry else {
                continue;
            };
            let delta = fields_at(&drho, &dslope, self.gradient, g);
            let p = R::noncollinear_slope(&self.point, tape, fields, &delta)?;
            potential[0][g] = p.n;
            for a in 0..3 {
                potential[a + 1][g] = p.m[a];
            }
            if self.gradient {
                for i in 0..3 {
                    flux[0][i][g] = p.flux_n[i];
                    for a in 0..3 {
                        flux[a + 1][i][g] = p.flux_m[i][a];
                    }
                }
            }
        }
        let sc: Vec<Option<&[R]>> = (0..4).map(|c| Some(potential[c].as_slice())).collect();
        let vc: Vec<Option<[&[R]; 3]>> = (0..4)
            .map(|c| {
                self.gradient.then(|| {
                    [
                        flux[c][0].as_slice(),
                        flux[c][1].as_slice(),
                        flux[c][2].as_slice(),
                    ]
                })
            })
            .collect();
        let (out, _) =
            engine.accumulate_weighted_matrices(None, &engine.grid.weight, &sc, &vc, &[], &[]);
        Ok(out)
    }
}
