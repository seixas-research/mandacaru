//! The nuclear and Hartree force fields of a density, contracted with it: no field per atom and
//! point is stored. The real-space part of every atom is formed at the point that reads it. The
//! reciprocal part enters in two transforms: the total field of all atoms at the points (for the
//! point that moves with its owner), and the transform of the weighted density, against which
//! every atom's coefficients are summed once. The cost is that of the transforms plus atoms
//! times vectors.
use super::*;

/// What the sweep of the forces reads of one density.
pub(in super::super) struct ForceSources<R> {
    /// The radial potentials of the Hartree remainder and their nodes, per atom.
    hartree: Option<(Vec<Vec<R>>, Vec<Vec<R>>)>,
    /// The nuclear charges, when the nuclear field is part of the pass.
    charges: Option<Vec<f64>>,
    /// The reciprocal coefficients of the nuclear field plus half the Hartree field,
    /// `[G * atoms + atom]`.
    atom: Vec<(R, R)>,
    /// The reciprocal field of all atoms together at the points of the sweep, in its order.
    field: Vec<[R; 3]>,
}

/// The points of a sweep: the irreducible ones of `sym`, or all of the grid.
fn sweep_points<R: GridReal + Erfc>(grid: &PeriodicGrid<R>, sym: Option<&Symmetric>) -> Vec<usize> {
    match sym {
        Some(s) => s.irr.iter().map(|&p| p as usize).collect(),
        None => (0..grid.len()).collect(),
    }
}

impl<R> ForceSources<R> {
    /// The reciprocal field of all atoms together at the `count` points of the sweep from the
    /// `first`.
    pub(in super::super) fn total_fields(&self, first: usize, count: usize) -> &[[R; 3]] {
        &self.field[first..first + count]
    }
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// The coefficients of the reciprocal part of every nucleus's field, `[G * atoms + atom]`.
    pub(super) fn nuclear_coefficients(
        &self,
        grid: &PeriodicGrid<R>,
        charges: &[f64],
    ) -> Vec<(f64, f64)> {
        let mut out = Vec::with_capacity(self.gvectors.len() * grid.rules.len());
        for (_, gv) in &self.gvectors {
            let g2 = gv[0] * gv[0] + gv[1] * gv[1] + gv[2] * gv[2];
            let f = 8. * PI / (self.cell.volume * g2)
                * (-g2 / (4. * ALPHA)).exp()
                * self.cell.kernel_factor(*gv, g2, None);
            for (a, rule) in grid.rules.iter().enumerate() {
                let phase =
                    -(gv[0] * rule.center[0] + gv[1] * rule.center[1] + gv[2] * rule.center[2]);
                out.push((-f * charges[a] * phase.cos(), -f * charges[a] * phase.sin()));
            }
        }
        out
    }

    /// The coefficients of the reciprocal part of every atom's Hartree field from the moments of
    /// its share of the density: `[atom][G]`.
    pub(super) fn hartree_coefficients(&self, moments: &[Vec<R>]) -> Vec<Vec<(R, R)>> {
        let nmodel = count(self.lmodel);
        let atoms = moments.len();
        let ng = self.gvectors.len();
        let mut out = vec![vec![(R::ZERO, R::ZERO); ng]; atoms];
        for ig in 0..ng {
            for a in 0..atoms {
                let (pc, ps) = self.phase[ig * atoms + a];
                let (mut re, mut im) = (R::ZERO, R::ZERO);
                for lm in 0..nmodel {
                    let l = (lm as f64).sqrt().floor() as usize;
                    let coefficient = self.model[ig * nmodel + lm] * moments[a][lm];
                    match l % 4 {
                        0 => re += coefficient,
                        1 => im -= coefficient,
                        2 => re -= coefficient,
                        _ => im += coefficient,
                    }
                }
                out[a][ig] = (re * pc - im * ps, re * ps + im * pc);
            }
        }
        out
    }

    /// The contracted form of the fields of the nuclei (`charges`) and of half the Hartree
    /// potential of `rho`. `None` where the fields are kept dense: the float32 route, which leaves
    /// each point owner's own terms out, a screened kernel, and a pass that has neither field.
    pub(in super::super) fn force_sources(
        &self,
        grid: &PeriodicGrid<R>,
        charges: Option<&[f64]>,
        rho: Option<&[R]>,
        sym: Option<&Symmetric>,
    ) -> Option<ForceSources<R>> {
        let nothing = charges.is_none() && rho.is_none();
        if nothing || std::mem::size_of::<R>() == 4 || self.omega.is_some() {
            return None;
        }
        // The near lists of a whole sweep are built here, outside its parallel region.
        if sym.is_none() {
            self.near_all(grid);
        }
        let atoms = grid.rules.len();
        let ng = self.gvectors.len();
        let mut atom = vec![(R::ZERO, R::ZERO); ng * atoms];
        if let Some(z) = charges {
            for (to, from) in atom.iter_mut().zip(self.nuclear_coefficients(grid, z)) {
                *to = (R::constant(from.0), R::constant(from.1));
            }
        }
        let hartree = rho.map(|rho| {
            let (potential, nodes, moments, _) = self.atom_potentials(grid, rho);
            let half = R::constant(0.5);
            for (a, row) in self.hartree_coefficients(&moments).iter().enumerate() {
                for (ig, &(re, im)) in row.iter().enumerate() {
                    let to = &mut atom[ig * atoms + a];
                    to.0 += half * re;
                    to.1 += half * im;
                }
            }
            (potential, nodes)
        });
        let total: Vec<(R, R)> = atom
            .chunks(atoms)
            .map(|row| {
                row.iter()
                    .fold((R::ZERO, R::ZERO), |s, c| (s.0 + c.0, s.1 + c.1))
            })
            .collect();
        let points = sweep_points(grid, sym);
        let field = self.gradient_at_points(&total, &points);
        Some(ForceSources {
            hartree,
            charges: charges.map(<[f64]>::to_vec),
            atom,
            field,
        })
    }

    /// The real-space part of the combined field of every atom at the point `point`, the
    /// `position`-th of the sweep (of the irreducible points when `sym` is set): `out[atom]`.
    pub(in super::super) fn near_fields(
        &self,
        grid: &PeriodicGrid<R>,
        sources: &ForceSources<R>,
        (position, point): (usize, usize),
        sym: bool,
        out: &mut [[R; 3]],
    ) {
        out.fill([R::ZERO; 3]);
        if let Some(z) = &sources.charges {
            let sa = ALPHA.sqrt();
            let p = grid.points[point];
            for (a, rule) in grid.rules.iter().enumerate() {
                let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
                let mut total = [0.; 3];
                for t in self.cell.translations_around(delta, NUCLEAR_REACH) {
                    let r: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                    let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                    if d < NUCLEAR_REACH && d > 1e-12 {
                        let f = z[a]
                            * (libm::erfc(sa * d) / (d * d)
                                + 2. * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d);
                        for k in 0..3 {
                            total[k] += f * r[k] / d;
                        }
                    }
                }
                out[a] = total.map(R::constant);
            }
        }
        let Some((potentials, nodes)) = &sources.hartree else {
            return;
        };
        let near = match sym {
            true => &self.near_irr[position],
            false => &self.near_all(grid)[point],
        };
        let lmax = self.lmax;
        let nlm = count(lmax);
        let half = R::constant(0.5);
        let mut y = vec![R::ZERO; nlm];
        let mut dy: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; nlm]);
        for &(a, delta) in near {
            let a = a as usize;
            let rule = &grid.rules[a];
            let field = remainder_gradient(
                lmax,
                (&potentials[a], &nodes[a], &rule.radial.r),
                delta,
                (&mut y, &mut dy),
            );
            for k in 0..3 {
                out[a][k] += half * field[k];
            }
        }
    }

    /// `sum_p w_p F_a(p)` of the reciprocal part of the combined field of every atom over the
    /// points of the sweep (the irreducible ones of `sym` when it is given): the weighted density
    /// is transformed once, and each atom is a sum over the vectors.
    pub(in super::super) fn contracted_fields(
        &self,
        grid: &PeriodicGrid<R>,
        sources: &ForceSources<R>,
        sym: Option<&Symmetric>,
        weights: &[R],
    ) -> Vec<[R; 3]> {
        let points = sweep_points(grid, sym);
        assert_eq!(points.len(), weights.len());
        let sums = self.to_vectors(points.len(), |i| points[i], |i| weights[i]);
        let atoms = grid.rules.len();
        let mut out = vec![[R::ZERO; 3]; atoms];
        for (ig, (row, (_, g))) in sources.atom.chunks(atoms).zip(&self.gvectors).enumerate() {
            let g = g.map(R::constant);
            for (o, &(cr, ci)) in out.iter_mut().zip(row) {
                let (re, im) = sums[ig];
                let amount = cr * im - ci * re;
                for k in 0..3 {
                    o[k] += amount * g[k];
                }
            }
        }
        out
    }
}
