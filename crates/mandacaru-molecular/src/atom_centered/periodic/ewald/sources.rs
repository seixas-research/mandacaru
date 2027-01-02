//! The nuclear and Hartree force fields of a density, contracted with it: no field per atom and
//! point is stored. The real-space part of every atom is formed at the point that reads it using
//! precomputed near-neighbor lists, cached 5-point Hermite end slopes, and zero-allocation
//! thread-local scratch. The reciprocal part enters in two transforms: the total field of all
//! atoms at the points (for the point that moves with its owner), and the transform of the
//! weighted density, against which every atom's coefficients are summed once.
use super::*;
use crate::atom_centered::hartree::Nodes;

/// What the sweep of the forces reads of one density.
pub(in super::super) struct ForceSources<R> {
    /// Per-atom Hartree remainder potentials, cached Hermite `Nodes`, f64 radii, and per-`l`
    /// radial tail cutoffs (`|v_{lm}(r)| > 1e-14`).
    hartree: Option<(Vec<Vec<R>>, Vec<Nodes<R>>, Vec<Vec<f64>>, Vec<Vec<f64>>)>,
    /// The nuclear charges and precomputed near-nuclear `(atom, offset)` flat CSR lists per sweep
    /// point (`(charges, offsets, entries)` — zero per-point heap allocations).
    charges: Option<(Vec<f64>, Vec<usize>, Vec<(u32, [f64; 3])>)>,
    /// The reciprocal coefficients of the nuclear field plus half the Hartree field,
    /// `[G * atoms + atom]`.
    atom: Vec<(R, R)>,
    /// The reciprocal field of all atoms together at the points of the sweep, in its order.
    field: Vec<[R; 3]>,
}

/// Reusable per-thread scratch for [`Electrostatics::near_fields`], eliminating per-point heap
/// allocations and dense `0..atoms` accumulation loops.
pub(in super::super) struct NearScratch<R> {
    y: Vec<R>,
    dy: [Vec<R>; 3],
    touched: Vec<(usize, [R; 3])>,
    slot: Vec<u32>,
}

impl<R: GridReal> NearScratch<R> {
    pub(in super::super) fn new(lmax: usize, atoms: usize) -> Self {
        let nlm = count(lmax);
        Self {
            y: vec![R::ZERO; nlm],
            dy: std::array::from_fn(|_| vec![R::ZERO; nlm]),
            touched: Vec::with_capacity(atoms.min(64)),
            slot: vec![u32::MAX; atoms],
        }
    }

    #[inline]
    pub(in super::super) fn entries(&self) -> &[(usize, [R; 3])] {
        &self.touched
    }

    #[inline]
    fn clear(&mut self) {
        for &(a, _) in &self.touched {
            self.slot[a] = u32::MAX;
        }
        self.touched.clear();
    }

    #[inline]
    fn add(&mut self, a: usize, f: [R; 3]) {
        let s = self.slot[a];
        if s == u32::MAX {
            self.slot[a] = self.touched.len() as u32;
            self.touched.push((a, f));
        } else {
            let entry = &mut self.touched[s as usize].1;
            for k in 0..3 {
                entry[k] += f[k];
            }
        }
    }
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
        let atoms = grid.rules.len();
        let mut out = vec![(0., 0.); self.gvectors.len() * atoms];
        out.par_chunks_mut(atoms)
            .zip(&self.gvectors)
            .for_each(|(row, (_, gv))| {
                let g2 = gv[0] * gv[0] + gv[1] * gv[1] + gv[2] * gv[2];
                let f = 8. * PI / (self.cell.volume * g2)
                    * (-g2 / (4. * ALPHA)).exp()
                    * self.cell.kernel_factor(*gv, g2, None);
                for (a, rule) in grid.rules.iter().enumerate() {
                    let phase =
                        -(gv[0] * rule.center[0] + gv[1] * rule.center[1] + gv[2] * rule.center[2]);
                    row[a] = (-f * charges[a] * phase.cos(), -f * charges[a] * phase.sin());
                }
            });
        out
    }

    /// The coefficients of the reciprocal part of every atom's Hartree field from the moments of
    /// its share of the density: `[atom][G]`.
    pub(super) fn hartree_coefficients(&self, moments: &[Vec<R>]) -> Vec<Vec<(R, R)>> {
        let nmodel = count(self.lmodel);
        let atoms = moments.len();
        let ng = self.gvectors.len();
        (0..atoms)
            .into_par_iter()
            .map(|a| {
                let q = &moments[a];
                let mut row = Vec::with_capacity(ng);
                for ig in 0..ng {
                    let (pc, ps) = self.phase[ig * atoms + a];
                    let (mut re, mut im) = (R::ZERO, R::ZERO);
                    let m_base = ig * nmodel;
                    for lm in 0..nmodel {
                        let l = lm.isqrt();
                        let coefficient = self.model[m_base + lm] * q[lm];
                        match l % 4 {
                            0 => re += coefficient,
                            1 => im -= coefficient,
                            2 => re -= coefficient,
                            _ => im += coefficient,
                        }
                    }
                    row.push((re * pc - im * ps, re * ps + im * pc));
                }
                row
            })
            .collect()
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
        let lmax = self.lmax;
        let hartree = rho.map(|rho| {
            let (potential, raw_nodes, moments, _) = self.atom_potentials_sym(grid, rho, sym);
            let half = R::constant(0.5);
            for (a, row) in self.hartree_coefficients(&moments).iter().enumerate() {
                for (ig, &(re, im)) in row.iter().enumerate() {
                    let to = &mut atom[ig * atoms + a];
                    to.0 += half * re;
                    to.1 += half * im;
                }
            }
            let cached_nodes: Vec<Nodes<R>> =
                raw_nodes.into_iter().map(Nodes::from_radii).collect();
            let radii_f64: Vec<Vec<f64>> = grid
                .rules
                .iter()
                .map(|rule| rule.radial.r.iter().map(|v| v.report()).collect())
                .collect();
            // Per-atom, per-`l` radial tail beyond which `|v_{lm}(r)| <= 1e-14`.
            let r_tail: Vec<Vec<f64>> = (0..atoms)
                .map(|a| {
                    let nr = radii_f64[a].len();
                    let r_max = radii_f64[a][nr - 1];
                    let v = &potential[a];
                    (0..=lmax)
                        .map(|l| {
                            let start = l * l;
                            let end = (l + 1) * (l + 1);
                            let mut last_k = None;
                            for k in (0..nr).rev() {
                                let mut any = false;
                                for lm in start..end {
                                    if v[lm * nr + k].report().abs() > 1e-14 {
                                        any = true;
                                        break;
                                    }
                                }
                                if any {
                                    last_k = Some(k);
                                    break;
                                }
                            }
                            match last_k {
                                None => -1.0,
                                Some(k) if k + 1 >= nr => f64::INFINITY,
                                Some(k) => radii_f64[a][(k + 2).min(nr - 1)].min(r_max),
                            }
                        })
                        .collect()
                })
                .collect();
            (potential, cached_nodes, radii_f64, r_tail)
        });
        let total: Vec<(R, R)> = atom
            .par_chunks(atoms)
            .map(|row| {
                row.iter()
                    .fold((R::ZERO, R::ZERO), |s, c| (s.0 + c.0, s.1 + c.1))
            })
            .collect();
        let points = sweep_points(grid, sym);
        let plan = match sym {
            Some(s) => self.plan_for_irr_slice(&s.irr),
            None => self.plan_for_all(),
        };
        let field = self.gradient_at_points_planned(&total, &points, plan);
        let charges_with_near = charges.map(|z| {
            // Precompute all periodic images within `NUCLEAR_REACH` of any grid point ONCE per atom
            // (eliminates `N_grid * N_atoms = 24.5M` heap-allocating `translations_around` calls).
            let mut max_g_r = 0.0_f64;
            for p in &grid.points {
                let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                if d > max_g_r {
                    max_g_r = d;
                }
            }
            let atom_nuc_imgs: Vec<(u32, Vec<[f64; 3]>)> = grid
                .rules
                .iter()
                .enumerate()
                .filter(|&(a, _)| z[a] != 0.0)
                .map(|(a, rule)| {
                    let c = rule.center;
                    let cn = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                    let r_search = NUCLEAR_REACH + max_g_r + cn + 1e-6;
                    let imgs: Vec<[f64; 3]> = self
                        .cell
                        .translations_around([0.0; 3], r_search)
                        .into_iter()
                        .map(|t| [c[0] + t.vector[0], c[1] + t.vector[1], c[2] + t.vector[2]])
                        .collect();
                    (a as u32, imgs)
                })
                .collect();
            let nr2 = NUCLEAR_REACH * NUCLEAR_REACH;
            let per_pt: Vec<Vec<(u32, [f64; 3])>> = points
                .par_iter()
                .map(|&point| {
                    let p = grid.points[point];
                    let mut list = Vec::with_capacity(16);
                    for (a, imgs) in &atom_nuc_imgs {
                        for &c in imgs {
                            let r = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                            let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                            if d2 < nr2 && d2 > 1e-24 {
                                list.push((*a, r));
                            }
                        }
                    }
                    list
                })
                .collect();
            let total_entries: usize = per_pt.iter().map(Vec::len).sum();
            let mut offsets = Vec::with_capacity(per_pt.len() + 1);
            let mut entries = Vec::with_capacity(total_entries);
            offsets.push(0);
            for list in per_pt {
                entries.extend_from_slice(&list);
                offsets.push(entries.len());
            }
            (z.to_vec(), offsets, entries)
        });
        Some(ForceSources {
            hartree,
            charges: charges_with_near,
            atom,
            field,
        })
    }

    /// The real-space part of the combined field of every touched atom at the point `point`, the
    /// `position`-th of the sweep (of the irreducible points when `sym` is set), written sparsely
    /// into `scratch`.
    pub(in super::super) fn near_fields(
        &self,
        grid: &PeriodicGrid<R>,
        sources: &ForceSources<R>,
        (position, point): (usize, usize),
        sym: bool,
        scratch: &mut NearScratch<R>,
    ) {
        scratch.clear();
        if let Some((z, offsets, entries)) = &sources.charges {
            let sa = ALPHA.sqrt();
            let two_sqrt_a_pi = 2. * (ALPHA / PI).sqrt();
            for &(a, r) in &entries[offsets[position]..offsets[position + 1]] {
                let a = a as usize;
                let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                let d = d2.sqrt();
                let f =
                    z[a] * (libm::erfc(sa * d) / d2 + two_sqrt_a_pi * (-ALPHA * d2).exp() / d) / d;
                scratch.add(
                    a,
                    [
                        R::constant(f * r[0]),
                        R::constant(f * r[1]),
                        R::constant(f * r[2]),
                    ],
                );
            }
        }
        let Some((potentials, nodes, radii_f64, r_tail)) = &sources.hartree else {
            return;
        };
        let near = match sym {
            true => &self.near_irr[position],
            false => &self.near_all(grid)[point],
        };
        let half = R::constant(0.5);
        for &(a, delta) in near {
            let a = a as usize;
            let field = remainder_gradient_cached(
                &potentials[a],
                &nodes[a],
                &radii_f64[a],
                &r_tail[a],
                delta,
                (&mut scratch.y, &mut scratch.dy),
            );
            scratch.add(a, [half * field[0], half * field[1], half * field[2]]);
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
        let plan = match sym {
            Some(s) => self.plan_for_irr_slice(&s.irr),
            None => self.plan_for_all(),
        };
        let sums = self.to_vectors_planned(plan, |i| weights[i]);
        let atoms = grid.rules.len();
        (0..atoms)
            .into_par_iter()
            .map(|a| {
                let mut acc = [R::ZERO; 3];
                for (ig, (_, g)) in self.gvectors.iter().enumerate() {
                    let (cr, ci) = sources.atom[ig * atoms + a];
                    let (re, im) = sums[ig];
                    let amount = cr * im - ci * re;
                    for k in 0..3 {
                        acc[k] += amount * R::constant(g[k]);
                    }
                }
                acc
            })
            .collect()
    }
}
