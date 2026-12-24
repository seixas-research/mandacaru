//! One Fock build of the crystal at fixed orbitals and occupations: the density and its gradient
//! at the points, the Hartree and exchange-correlation fields, the exact-exchange operators of a
//! hybrid, the energies of the density and the new Fock matrix of every block. The
//! self-consistent loop in [`super::Solid::solve_state`] calls it once per iteration; the
//! embedding calls it for fixed densities.
use super::super::{bloch::Cx, grid::Symmetric, nonlocal};
use super::{hermitian, Flip, Matrix, Options, Solid};
use crate::atom_centered::gradient::xc_fields;
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;

/// The result of one Fock build.
pub(super) struct Pass<R: MolecularReal> {
    pub next: Vec<Matrix<R>>,
    pub rho: Vec<R>,
    pub v_h: Vec<R>,
    pub scalar: Vec<Vec<R>>,
    pub vector: Vec<[Vec<R>; 3]>,
    pub tau_slope: Vec<Vec<R>>,
    pub eps: Vec<R>,
    pub total_gradient: Vec<Vec<R>>,
    pub e_h: R,
    pub e_xc: R,
    pub e_exact: R,
    pub e_kin: R,
    pub e_en: R,
    /// The `+U` energy and the shell occupations (`[channel][shell]`; empty without a request).
    pub e_hubbard: R,
    pub hubbard_n: Vec<Vec<DMatrix<R>>>,
    pub grid_electrons: f64,
}

impl<R: MolecularReal> Solid<R> {
    /// The Fock matrices (one per block, channel-major) of the density of `coefficients` filled
    /// as `occupations` say, with the energies of that density.
    pub(super) fn fock_pass(
        &self,
        options: &Options,
        (exact, omega): (f64, f64),
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (channels, degeneracy): (usize, f64),
        flip: Option<&Flip<R>>,
    ) -> Result<Pass<R>> {
        let definition = mandacaru_models::functional(&options.functional)?;
        let nonlocal_b = definition.nonlocal_b;
        let kind = definition.semilocal;
        let gradient = kind.gradient();
        let meta = kind.meta();
        let m = self.m();
        let n = self.grid.len();
        let nk = self.kpoints.len();
        let blocks = channels * nk;
        let nk_of = |b: usize| b % nk;
        let half = R::constant(0.5);
        let mut exchange_operators: Vec<Matrix<R>> = vec![];
        let mut e_exact = R::ZERO;
        // Whether the exchange was built on the pair classes of the space group: every block's
        // occupied space is then invariant under it, and so are the density and its fields.
        let mut grouped = false;
        if exact > 0. {
            (exchange_operators, e_exact) = match self.exchange_matrices_group(
                coefficients,
                occupations,
                (exact, omega),
                degeneracy,
            )? {
                Some(done) => {
                    grouped = true;
                    done
                }
                None => {
                    self.exchange_matrices(coefficients, occupations, (exact, omega), degeneracy)?
                }
            };
        }
        // The semilocal sweeps (bands, density, exchange-correlation fields and their matrix
        // elements) run on the irreducible points of the space group when the state keeps it, and
        // the matrices are completed over the group; a state that does not keep it, a flip, a
        // `+U` shell or a nonlocal functional takes the whole grid.
        let wedge: Option<(&Symmetric, Vec<Matrix<R>>)> = if flip.is_none()
            && nonlocal_b.is_none()
            && !self.has_hubbard()
            && (exact == 0. || grouped)
        {
            self.wedge_lifts(coefficients, occupations)
        } else {
            None
        };
        // Without the one-block wedge, the k-points whose little group the state keeps sweep the
        // points irreducible under it (the density is carried to the orbits, the matrices are
        // completed over the little group); the others sweep the whole grid.
        let kgroups: Vec<Option<&super::kgroups::KGroup<R>>> = if wedge.is_none()
            && flip.is_none()
            && nonlocal_b.is_none()
            && !self.has_hubbard()
            && (exact == 0. || grouped)
        {
            self.active_k_groups_collinear(coefficients, occupations, channels)
        } else {
            vec![None; nk]
        };
        eprintln!(
            "DBG kgroups active {}/{} available {} wedge {}",
            kgroups.iter().filter(|k| k.is_some()).count(),
            nk,
            self.k_groups().iter().filter(|k| k.is_some()).count(),
            wedge.is_some()
        );
        let pts: Vec<usize> = match &wedge {
            Some((s, _)) => s.irr.iter().map(|&p| p as usize).collect(),
            None => (0..n).collect(),
        };
        let np = pts.len();
        let owned: Option<Vec<(Cx<R>, [Cx<R>; 3])>> = wedge.as_ref().map(|_| {
            self.bloch
                .iter()
                .map(|b| {
                    (
                        pick_points(&b.value, &pts),
                        std::array::from_fn(|a| pick_points(&b.gradient[a], &pts)),
                    )
                })
                .collect()
        });
        let at = |k: usize| -> (&Cx<R>, &[Cx<R>; 3]) {
            match &owned {
                Some(v) => (&v[k].0, &v[k].1),
                None => (&self.bloch[k].value, &self.bloch[k].gradient),
            }
        };
        // The weight each sweep point carries into a matrix element: its own weight on the whole
        // grid, `w mult / |G|` on a representative (the group sum restores the orbit).
        let share: Vec<R> = match &wedge {
            Some((s, _)) => (0..np)
                .map(|i| self.weight[pts[i]] * R::constant(s.mult[i] / s.len() as f64))
                .collect(),
            None => self.weight.clone(),
        };
        // The density and its gradient at the sweep points.
        let mut rho_c: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; np]).collect();
        let mut grho_c: Vec<[Vec<R>; 3]> = (0..channels)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; np]))
            .collect();
        let mut tau_c: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; np]).collect();
        // With a spin-flip operation the down density is the up density turned, below.
        let summed = if flip.is_some() { nk } else { blocks };
        for b in 0..summed {
            let (k, ch) = (nk_of(b), b / nk);
            let used: Vec<usize> = (0..m)
                .filter(|&i| occupations[b][i] > R::constant(1e-14))
                .collect();
            if used.is_empty() {
                continue;
            }
            let c = DMatrix::from_fn(m, used.len(), |a, i| coefficients[b][(a, used[i])]);
            let wk = R::constant(self.kpoints[k].weight);
            let sweep = (gradient, meta);
            match kgroups[k] {
                Some(kg) => {
                    let np_k = kg.points.len();
                    let mut rho_k = vec![R::ZERO; np_k];
                    let mut grho_k: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; np_k]);
                    let mut tau_k = vec![R::ZERO; np_k];
                    add_density(
                        (&kg.value, &kg.gradient),
                        (&c, &used, &occupations[b], wk),
                        sweep,
                        (&mut rho_k, &mut grho_k, &mut tau_k),
                    );
                    let sub = &kg.sub;
                    let r = expand_scalar(sub, &rho_k);
                    rho_c[ch].iter_mut().zip(&r).for_each(|(t, v)| *t += *v);
                    if gradient {
                        let gr = expand_vector(sub, &grho_k);
                        for a in 0..3 {
                            grho_c[ch][a]
                                .iter_mut()
                                .zip(&gr[a])
                                .for_each(|(t, v)| *t += *v);
                        }
                    }
                    if meta {
                        let t = expand_scalar(sub, &tau_k);
                        tau_c[ch].iter_mut().zip(&t).for_each(|(a, v)| *a += *v);
                    }
                }
                None => {
                    let (value, derivative) = at(k);
                    add_density(
                        (value, derivative),
                        (&c, &used, &occupations[b], wk),
                        sweep,
                        (&mut rho_c[ch], &mut grho_c[ch], &mut tau_c[ch]),
                    );
                }
            }
        }
        // The density of a state of the space group is the average over its operations (the
        // k-points of the mesh need not all be summed to get a symmetric one).
        let sym = if exact > 0. {
            self.sym.as_ref().filter(|_| grouped)
        } else {
            self.active_symmetry(exact)
        };
        if let (Some(sym), None) = (sym, &wedge) {
            for c in 0..channels {
                average_scalar(sym, &mut rho_c[c]);
                if gradient {
                    average_vector(sym, &mut grho_c[c]);
                }
                if meta {
                    average_scalar(sym, &mut tau_c[c]);
                }
            }
        }
        // `rho_dn(g p) = rho_up(p)`, `grad rho_dn(g p) = S grad rho_up(p)`.
        if let Some(f) = flip {
            let s = f.rotation;
            for (p, &q) in f.perm.iter().enumerate() {
                let q = q as usize;
                rho_c[1][q] = rho_c[0][p];
                if meta {
                    tau_c[1][q] = tau_c[0][p];
                }
                if gradient {
                    for a in 0..3 {
                        grho_c[1][a][q] =
                            (0..3).map(|b| R::constant(s[a][b]) * grho_c[0][b][p]).sum();
                    }
                }
            }
        }
        let rho_sweep: Vec<R> = (0..np)
            .map(|g| rho_c.iter().map(|r| r[g]).fold(R::ZERO, |a, b| a + b))
            .collect();
        let rho: Vec<R> = match &wedge {
            Some((s, _)) => expand_scalar(s, &rho_sweep),
            None => rho_sweep.clone(),
        };
        // The potentials.
        let (v_map, v_adjoint) = match sym {
            Some(sym) => (
                self.es.hartree_sym(&self.grid, sym, &rho)?,
                self.es.hartree_adjoint_sym(&self.grid, sym, &rho)?,
            ),
            None => (
                self.es.hartree(&self.grid, &rho)?,
                self.es.hartree_adjoint(&self.grid, &rho)?,
            ),
        };
        let v_h: Vec<R> = v_map
            .iter()
            .zip(&v_adjoint)
            .map(|(a, b)| (*a + *b) * half)
            .collect();
        let grid_electrons = (0..n).map(|g| self.weight[g] * rho[g]).sum::<R>().report();
        let e_h: R = (0..n).map(|g| self.weight[g] * rho[g] * v_h[g]).sum::<R>() * half;
        let (rho_s, grho_s): (Vec<Vec<R>>, Vec<[Vec<R>; 3]>) = if channels == 1 {
            (
                vec![rho_sweep.iter().map(|r| *r * half).collect()],
                if gradient {
                    vec![std::array::from_fn(|a| {
                        grho_c[0][a].iter().map(|v| *v * half).collect()
                    })]
                } else {
                    vec![]
                },
            )
        } else {
            (
                rho_c.clone(),
                if gradient { grho_c.clone() } else { vec![] },
            )
        };
        let tau_s: Vec<Vec<R>> = if !meta {
            vec![]
        } else if channels == 1 {
            vec![tau_c[0].iter().map(|t| *t * half).collect()]
        } else {
            tau_c.clone()
        };
        // The energy of a representative counts its whole orbit.
        let xc_weight: Vec<R> = match &wedge {
            Some((s, _)) => (0..np)
                .map(|i| self.weight[pts[i]] * R::constant(s.mult[i]))
                .collect(),
            None => self.weight.clone(),
        };
        // On the k-mesh route (no one-block wedge) the density was averaged over the group, so
        // its exchange-correlation fields are invariant too: they are evaluated at the
        // irreducible points and carried to the orbits (a spin-flip pair or a nonlocal
        // functional keeps the whole grid).
        let xc_group = sym.filter(|_| wedge.is_none() && flip.is_none() && nonlocal_b.is_none());
        let (mut e_xc, mut scalar, mut vector, mut tau_slope, mut eps) = match xc_group {
            Some(s) => {
                let pick = |f: &[R]| -> Vec<R> { s.irr.iter().map(|&p| f[p as usize]).collect() };
                let weights: Vec<R> = s
                    .irr
                    .iter()
                    .zip(&s.mult)
                    .map(|(&p, &mult)| self.weight[p as usize] * R::constant(mult))
                    .collect();
                let rho_w: Vec<Vec<R>> = rho_s.iter().map(|f| pick(f)).collect();
                let grho_w: Vec<[Vec<R>; 3]> = grho_s
                    .iter()
                    .map(|g| std::array::from_fn(|a| pick(&g[a])))
                    .collect();
                let tau_w: Vec<Vec<R>> = tau_s.iter().map(|f| pick(f)).collect();
                let (e, scalar, vector, tau_slope, eps) =
                    xc_fields(&options.functional, &weights, &rho_w, &grho_w, &tau_w)?;
                (
                    e,
                    scalar.iter().map(|f| expand_scalar(s, f)).collect(),
                    vector.iter().map(|f| expand_vector(s, f)).collect(),
                    tau_slope.iter().map(|f| expand_scalar(s, f)).collect(),
                    expand_scalar(s, &eps),
                )
            }
            None => xc_fields(&options.functional, &xc_weight, &rho_s, &grho_s, &tau_s)?,
        };
        // The rVV10 pair sum over the lattice images: its energy, its fields and its share of
        // the energy per unit weight.
        let mut total_gradient: Vec<Vec<R>> = vec![];
        if let Some(b) = nonlocal_b {
            let total: Vec<Vec<R>> = (0..3)
                .map(|a| {
                    (0..n)
                        .map(|g| grho_c.iter().map(|c| c[a][g]).sum::<R>())
                        .collect()
                })
                .collect();
            let sigma: Vec<R> = (0..n)
                .map(|g| (0..3).map(|a| total[a][g] * total[a][g]).sum())
                .collect();
            let nl = nonlocal::evaluate(
                &self.grid.points,
                &self.weight,
                (&rho, &sigma),
                (b, R::WEIGHT_CUTOFF),
                (&self.grid.cell, options.nonlocal_reach),
            );
            e_xc += nl.energy;
            for c in 0..channels {
                for g in 0..n {
                    scalar[c][g] += nl.density[g];
                    for (a, t) in total.iter().enumerate() {
                        vector[c][a][g] += R::constant(2.) * nl.sigma[g] * t[g];
                    }
                }
            }
            for g in 0..n {
                eps[g] += nl.weight_derivative[g];
            }
            total_gradient = total;
        }
        let v_eff: Vec<Vec<R>> = (0..channels)
            .map(|c| {
                (0..np)
                    .map(|g| (v_h[pts[g]] + scalar[c][g]) * share[g])
                    .collect()
            })
            .collect();
        let field: Vec<Option<[Vec<R>; 3]>> = (0..channels)
            .map(|c| {
                gradient.then(|| {
                    std::array::from_fn(|a| (0..np).map(|g| vector[c][a][g] * share[g]).collect())
                })
            })
            .collect();
        // The energy of the density just diagonalized.
        let (mut e_kin, mut e_en) = (R::ZERO, R::ZERO);
        for b in 0..summed {
            let k = nk_of(b);
            let wk = R::constant(self.kpoints[k].weight);
            for (i, f) in occupations[b].iter().enumerate() {
                if *f <= R::constant(1e-14) {
                    continue;
                }
                let c = coefficients[b].column(i);
                let t = (c.adjoint() * &self.kinetic[k] * c)[(0, 0)].re;
                let v = (c.adjoint() * &self.nuclear[k] * c)[(0, 0)].re;
                e_kin += wk * *f * t;
                e_en += wk * *f * v;
            }
        }
        // The kinetic and nuclear energies of the two channels are equal in a flip-symmetric state.
        if flip.is_some() {
            e_kin *= R::constant(2.);
            e_en *= R::constant(2.);
        }
        // The `+U` shells: the occupations of the Loewdin shells, the energy and the potential
        // each block receives.
        let (mut e_hubbard, mut hubbard_n, mut hubbard_v) = (R::ZERO, vec![], vec![]);
        if self.has_hubbard() {
            hubbard_n = self.hubbard_occupations(coefficients, occupations, channels, exact);
            let shifts = self.hubbard_shifts(&options.hubbard_shift);
            (e_hubbard, hubbard_v) = self.hubbard_potentials(&hubbard_n, &shifts)?;
        }
        let mut next = vec![];
        for blk in 0..summed {
            let (k, ch) = (nk_of(blk), blk / nk);
            if let Some(kg) = kgroups[k] {
                // The block on the points irreducible under the little group of its k-point.
                let pk = &kg.points;
                let npk = pk.len();
                let v: Vec<R> = (0..npk)
                    .map(|g| (v_h[pk[g]] + scalar[ch][pk[g]]) * kg.share[g])
                    .collect();
                let ones = vec![R::ONE; npk];
                let mut f = Cx::cross(&kg.value, &kg.value, &v);
                if gradient {
                    let u: [Vec<R>; 3] = std::array::from_fn(|a| {
                        (0..npk)
                            .map(|g| vector[ch][a][pk[g]] * kg.share[g])
                            .collect()
                    });
                    let grad = Cx::combine(&kg.gradient, &u);
                    f += Cx::cross(&kg.value, &grad, &ones);
                    f += Cx::cross(&grad, &kg.value, &ones);
                }
                if meta {
                    let w: Vec<R> = (0..npk)
                        .map(|g| half * tau_slope[ch][pk[g]] * kg.share[g])
                        .collect();
                    for ax in 0..3 {
                        f += Cx::cross(&kg.gradient[ax], &kg.gradient[ax], &w);
                    }
                }
                let mut done = Matrix::<R>::zeros(m, m);
                for u in &kg.orbital {
                    done += u * &f * u.adjoint();
                }
                let mut f = &self.kinetic[k] + &self.nuclear[k] + done;
                if exact > 0. {
                    f += &exchange_operators[blk];
                }
                if !hubbard_v.is_empty() {
                    f += self.hubbard_fock(k, &hubbard_v[ch]);
                }
                next.push(hermitian(&f));
                continue;
            }
            let (value, derivative) = at(k);
            let mut f = if wedge.is_some() {
                Matrix::<R>::zeros(m, m)
            } else {
                &self.kinetic[k] + &self.nuclear[k]
            };
            f += Cx::cross(value, value, &v_eff[ch]);
            if let Some(u) = &field[ch] {
                let grad = Cx::combine(derivative, u);
                f += Cx::cross(value, &grad, &vec![R::ONE; np]);
                f += Cx::cross(&grad, value, &vec![R::ONE; np]);
            }
            if meta {
                let w: Vec<R> = (0..np)
                    .map(|g| half * tau_slope[ch][g] * share[g])
                    .collect();
                for ax in 0..3 {
                    f += Cx::cross(&derivative[ax], &derivative[ax], &w);
                }
            }
            if let Some((_, lifts)) = &wedge {
                let mut done = Matrix::<R>::zeros(m, m);
                for u in lifts {
                    done += u * &f * u.adjoint();
                }
                f = &self.kinetic[k] + &self.nuclear[k] + done;
            }
            if exact > 0. {
                f += &exchange_operators[blk];
            }
            if !hubbard_v.is_empty() {
                f += self.hubbard_fock(k, &hubbard_v[ch]);
            }
            next.push(hermitian(&f));
        }
        if let Some(f) = flip {
            let down = f.matrices(&next);
            next.extend(down.iter().map(hermitian));
        }

        // The fields of the representatives go to every point of their orbits.
        if let Some((s, _)) = &wedge {
            scalar = scalar.iter().map(|f| expand_scalar(s, f)).collect();
            tau_slope = tau_slope.iter().map(|f| expand_scalar(s, f)).collect();
            eps = expand_scalar(s, &eps);
            vector = vector.iter().map(|f| expand_vector(s, f)).collect();
        }

        Ok(Pass {
            next,
            rho,
            v_h,
            scalar,
            vector,
            tau_slope,
            eps,
            total_gradient,
            e_h,
            e_xc,
            e_exact,
            e_kin,
            e_en,
            e_hubbard,
            hubbard_n,
            grid_electrons,
        })
    }
}

/// The density, its gradient and the kinetic density of the used bands of one block at the
/// points of the tables, added to the accumulators.
pub(super) fn add_density<R: MolecularReal>(
    (value, derivative): (&Cx<R>, &[Cx<R>; 3]),
    (c, used, occupation, wk): (&DMatrix<num_complex::Complex<R>>, &[usize], &[R], R),
    (gradient, meta): (bool, bool),
    (rho, grho, tau): (&mut [R], &mut [Vec<R>; 3], &mut [R]),
) {
    let np = rho.len();
    let (pr, pi) = value.bands(c);
    for (i, &band) in used.iter().enumerate() {
        let f = wk * occupation[band];
        for g in 0..np {
            rho[g] += f * (pr[(g, i)] * pr[(g, i)] + pi[(g, i)] * pi[(g, i)]);
        }
    }
    if gradient {
        for ax in 0..3 {
            let (dr, di) = derivative[ax].bands(c);
            for (i, &band) in used.iter().enumerate() {
                let f = wk * occupation[band] * R::constant(2.);
                for g in 0..np {
                    grho[ax][g] += f * (pr[(g, i)] * dr[(g, i)] + pi[(g, i)] * di[(g, i)]);
                    if meta {
                        tau[g] += f
                            * R::constant(0.25)
                            * (dr[(g, i)] * dr[(g, i)] + di[(g, i)] * di[(g, i)]);
                    }
                }
            }
        }
    }
}

/// The columns `points` of a Bloch-sum table.
fn pick_points<R: MolecularReal>(c: &Cx<R>, points: &[usize]) -> Cx<R> {
    Cx {
        re: c.re.select_columns(points.iter()),
        im: c.im.as_ref().map(|i| i.select_columns(points.iter())),
    }
}

/// A scalar field of the group invariant state from its values at the irreducible points to
/// every point of the grid: `f(g p) = f(p)`.
pub(super) fn expand_scalar<R: MolecularReal>(sym: &Symmetric, f: &[R]) -> Vec<R> {
    let mut out = vec![R::ZERO; sym.perm[0].len()];
    for perm in &sym.perm {
        for (i, &p) in sym.irr.iter().enumerate() {
            out[perm[p as usize] as usize] = f[i];
        }
    }
    out
}

/// A gradient-like field from the irreducible points to the grid: `f(g p) = S_g f(p)`.
pub(super) fn expand_vector<R: MolecularReal>(sym: &Symmetric, f: &[Vec<R>; 3]) -> [Vec<R>; 3] {
    let n = sym.perm[0].len();
    let mut out: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
    for (perm, s) in sym.perm.iter().zip(&sym.rotations) {
        for (i, &p) in sym.irr.iter().enumerate() {
            let q = perm[p as usize] as usize;
            for a in 0..3 {
                out[a][q] = (0..3).map(|b| R::constant(s[a][b]) * f[b][i]).sum();
            }
        }
    }
    out
}

impl<R: MolecularReal> Solid<R> {
    /// The group and the lifts of its operations on the Bloch sums when the sweeps of a state may
    /// run on the irreducible points: one k-point at Gamma, no antiunitary operation, and every
    /// block's density matrix invariant under the lifts (a partly filled degenerate shell that
    /// breaks the group fails it, and the whole grid is swept).
    fn wedge_lifts(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
    ) -> Option<(&Symmetric, Vec<Matrix<R>>)> {
        let (sym, shells) = (self.sym.as_ref()?, self.lift_shells.as_ref()?);
        if sym.len() < 2
            || self.kpoints.len() != 1
            || sym.reversal.iter().any(|&r| r)
            || self.kpoints[0].fraction.iter().any(|f| f.abs() > 1e-12)
        {
            return None;
        }
        let m = self.m();
        let lifts: Vec<Matrix<R>> = (0..sym.len())
            .map(|g| self.orbital_lift(shells, 0, g))
            .collect();
        for (c, occ) in coefficients.iter().zip(occupations) {
            let mut p = Matrix::<R>::zeros(m, m);
            for i in Self::used_bands(occ) {
                p += c.column(i)
                    * c.column(i).adjoint()
                    * num_complex::Complex::new(occ[i], R::ZERO);
            }
            let biggest = |a: &Matrix<R>| {
                a.iter()
                    .map(|z| z.re.hyp(z.im))
                    .fold(R::ZERO, |x, y| if y > x { y } else { x })
            };
            let limit = R::constant(1e-9).larger(R::constant(1e3) * R::EPS) * biggest(&p);
            for u in &lifts {
                if biggest(&(u * &p * u.adjoint() - &p)) > limit {
                    return None;
                }
            }
        }
        Some((sym, lifts))
    }
}

/// `f(r) -> (1/|G|) sum_g f(g r)` for a scalar field at the points.
pub(super) fn average_scalar<R: MolecularReal>(sym: &super::super::grid::Symmetric, f: &mut [R]) {
    let inverse = R::constant(1. / sym.len() as f64);
    let source = f.to_vec();
    f.iter_mut().enumerate().for_each(|(p, v)| {
        let mut total = R::ZERO;
        for perm in &sym.perm {
            total += source[perm[p] as usize];
        }
        *v = total * inverse;
    });
}

/// The same for a gradient field: `(grad f)_sym(r) = (1/|G|) sum_g S_g^T (grad f)(g r)`.
pub(super) fn average_vector<R: MolecularReal>(
    sym: &super::super::grid::Symmetric,
    f: &mut [Vec<R>; 3],
) {
    let inverse = R::constant(1. / sym.len() as f64);
    let source = f.clone();
    for a in 0..3 {
        for p in 0..f[a].len() {
            let mut total = R::ZERO;
            for (perm, s) in sym.perm.iter().zip(&sym.rotations) {
                let q = perm[p] as usize;
                for b in 0..3 {
                    total += R::constant(s[b][a]) * source[b][q];
                }
            }
            f[a][p] = total * inverse;
        }
    }
}
