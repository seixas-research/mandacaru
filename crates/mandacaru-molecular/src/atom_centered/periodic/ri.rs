//! The Coulomb-metric density fit (RI-V) of the exact exchange of a crystal at one k-point. A pair
//! density `conj(psi_j) psi_a` of Bloch functions is periodic, and so is each auxiliary function
//! `chi_P` (the auxiliary density of [`mandacaru_basis::auxiliary`] summed over the lattice
//! images). The lattice Hartree map `K` (the multipole/Ewald map of the solid, or its short-range
//! form) is applied once to every auxiliary function: `Phi_P = K chi_P`, the mean of the map and
//! its adjoint like the pair potentials of the exact route. The metric is `V_PQ = (chi_P|K chi_Q)`
//! and the three-center integrals `T^P_ja = (rho_ja|K chi_P)` are quadratures on the grid, so that
//! `(ja|jb) ~ sum_PQ conj(T^P_ja) (V^-1)_PQ T^Q_jb`: the exchange operator is built from `naux`
//! potentials fixed for the geometry instead of one Poisson solve per band pair and iteration.
//! The Hartree map drops the average of its density, so the metric and the three-center integrals
//! are the integrals of the neutralized crystal on both routes alike, and the isolated-hole
//! (Madelung) term of the exact route is unchanged.
use super::{
    bloch,
    ewald::{Electrostatics, Radials},
    exchange::{madelung, Terms},
    grid::Symmetric,
    lattice::KPoint,
    solid::{Solid, State},
};
use crate::atom_centered::{
    engine::column_scaled,
    ri::{inverse_root_above, symmetrized},
};
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::{
    auxiliary::{valence_l, AuxiliaryBasis, Compensation, FitMethod},
    Basis, Orbital,
};
use mandacaru_math::{gemm::real_product, linalg::real_eigen, Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::{Arc, Mutex, OnceLock};

type Matrix<R> = DMatrix<Complex<R>>;

/// The short-ranged potentials of the auxiliary functions (their densities less a Gaussian of
/// the same multipole) as orbitals at the atoms, with the numbers of each species.
type Short = (Vec<Orbital>, Vec<Vec<Compensation>>);

/// The auxiliary basis of a crystal's basis: the densities as orbitals at the cell atoms, the
/// atom of each, and the tables built per kernel.
pub(super) struct Fit<R: MolecularReal> {
    pub orbitals: Vec<Orbital>,
    aux: AuxiliaryBasis,
    centers: Vec<[f64; 3]>,
    /// The fit of a pair uses the auxiliary functions of its two atoms only (RI-LVL).
    pub local: bool,
    pub(super) atom: Vec<usize>,
    tables: Mutex<Vec<(u64, Arc<Tables<R>>)>>,
    /// The tables of each wave vector of a k mesh (see [`super::ri_k`]), by kernel and vector.
    pub(super) waves: Mutex<Vec<WaveKey<R>>>,
    /// The short-ranged potentials and the radial data of the metric, built once.
    short: OnceLock<Short>,
    radials: OnceLock<Radials<R>>,
}

/// A wave vector's tables with the kernel (the bits of its range) and the vector (nanounits of
/// the reciprocal basis) they were built for.
pub(super) type WaveKey<R> = ((u64, [i64; 3]), Arc<super::ri_k::WaveTables<R>>);

/// The potentials of the auxiliary functions at the grid points, their metric and what the
/// exchange needs of them.
pub(super) struct Tables<R> {
    /// `V_PQ`, the metric of the auxiliary functions, with no grid (see the `ewald` metric).
    pub(super) metric: DMatrix<R>,
    /// `Phi_P(g) = K chi_P` (`naux x points`).
    pub phi: DMatrix<R>,
    /// `w_g Phi_P(g)`.
    pub phi_w: DMatrix<R>,
    /// `R` with `R R^T = V^-1` (`naux x rank`), and that product.
    pub root: DMatrix<R>,
    pub inverse: DMatrix<R>,
    /// The local blocks of a localized fit (see [`super::ri_local`]; empty otherwise).
    pub local: Vec<Option<super::ri_local::LocalBlock<R>>>,
}

impl<R: MolecularReal> Fit<R> {
    /// Build an on-demand whole-cell RI-V auxiliary basis tuned for periodic `NAO` $G_0W_0$
    /// and BSE (`l_max = 4`, `threshold = 1e-3`, or the user's explicit `basis.fit` options when
    /// specified), balancing sub-0.05 eV QP accuracy with high efficiency.
    pub(super) fn build_default(ctx: &Context, basis: &Basis, numbers: &[u8]) -> Result<Self> {
        let atoms = basis.orbitals.iter().map(|o| o.atom + 1).max().unwrap_or(0);
        let mut centers = vec![[0.; 3]; atoms];
        for o in basis.orbitals.iter().rev() {
            centers[o.atom] = o.center;
        }
        let valence: Vec<usize> = numbers.iter().map(|&z| valence_l(z)).collect();
        let options = match basis.fit.as_ref() {
            Some(spec) => spec.options.clone(),
            None => mandacaru_basis::auxiliary::AuxiliaryOptions {
                threshold: 1e-3,
                l_max: 4,
                extra: None,
            },
        };
        let aux = AuxiliaryBasis::new(ctx, basis, &valence, &options)?;
        let (orbitals, _) = aux.orbitals(&centers)?;
        let atom = orbitals.iter().map(|o| o.atom).collect();
        Ok(Self {
            orbitals,
            aux,
            centers,
            local: false,
            atom,
            tables: Mutex::new(vec![]),
            waves: Mutex::new(vec![]),
            short: OnceLock::new(),
            radials: OnceLock::new(),
        })
    }

    /// The auxiliary basis a basis with a `"fit"` entry asks for (`None` without one).
    pub(super) fn new(ctx: &Context, basis: &Basis, numbers: &[u8]) -> Result<Option<Self>> {
        let Some(spec) = basis.fit.as_ref() else {
            return Ok(None);
        };
        let atoms = basis.orbitals.iter().map(|o| o.atom + 1).max().unwrap_or(0);
        let mut centers = vec![[0.; 3]; atoms];
        for o in basis.orbitals.iter().rev() {
            centers[o.atom] = o.center;
        }
        // The localized fit, whose pair sees only the functions of its two atoms, wants the
        // richer default for any set that stops at `p` as well (as for a molecule).
        let local = spec.method == FitMethod::Local;
        let valence: Vec<usize> = numbers
            .iter()
            .map(|&z| {
                let l = valence_l(z);
                if local {
                    l.max(1)
                } else {
                    l
                }
            })
            .collect();
        let aux = AuxiliaryBasis::new(ctx, basis, &valence, &spec.options)?;
        let (orbitals, _) = aux.orbitals(&centers)?;
        let atom = orbitals.iter().map(|o| o.atom).collect();
        Ok(Some(Self {
            orbitals,
            aux,
            centers,
            local,
            atom,
            tables: Mutex::new(vec![]),
            waves: Mutex::new(vec![]),
            short: OnceLock::new(),
            radials: OnceLock::new(),
        }))
    }
}

impl<R: MolecularReal> Fit<R> {
    /// The short-ranged potentials for Gaussians of the exponent `alpha` (that of the cell).
    fn short(&self, ctx: &Context, alpha: f64) -> Result<&Short> {
        if let Some(held) = self.short.get() {
            return Ok(held);
        }
        let (local, numbers) = self.aux.compensated(ctx, alpha)?;
        let (_, potentials) = local.orbitals(&self.centers)?;
        Ok(self.short.get_or_init(|| (potentials, numbers)))
    }

    fn radials(&self, ctx: &Context) -> Result<&Radials<R>> {
        if let Some(held) = self.radials.get() {
            return Ok(held);
        }
        let built = Radials::new(ctx, &self.aux)?;
        Ok(self.radials.get_or_init(|| built))
    }
}

/// The part of the metric's weight that comes from the floor of its pseudo-inverse: the kept
/// eigenvectors turn into the discarded ones as the geometry changes. With `V = U l U^T`, kept
/// `a` and discarded `b`, the first divided difference of `1/l` gives
/// `Gamma_ab = -(U^T M U)_ab / (l_a - l_b)`, where `M_PQ = sum_g w R_P Phi_Q`.
fn floor_coupling<R: MolecularReal>(tables: &Tables<R>, r_sum: &DMatrix<R>) -> Result<DMatrix<R>> {
    let metric = tables.metric.clone();
    let naux = metric.nrows();
    let (values, vectors) = real_eigen(metric)?;
    let top = values.last().copied().unwrap_or(R::ZERO);
    let floor = top * R::constant(METRIC_FLOOR);
    let mix = real_product(r_sum, &tables.phi_w.transpose());
    let turned = real_product(&real_product(&vectors.transpose(), &mix), &vectors);
    let mut coupling = DMatrix::<R>::zeros(naux, naux);
    for a in (0..naux).filter(|&a| values[a] > floor) {
        for b in (0..naux).filter(|&b| values[b] <= floor) {
            let v = R::ZERO - turned[(a, b)] / (values[a] - values[b]);
            coupling[(a, b)] = v;
            coupling[(b, a)] = v;
        }
    }
    Ok(real_product(
        &real_product(&vectors, &coupling),
        &vectors.transpose(),
    ))
}

/// The values of a block's bands at the points: one `(re, im)` pair of `points x bands` planes per
/// spin component (one for a collinear state, two for a spinor).
pub(super) struct Bands<R>(pub Vec<(DMatrix<R>, DMatrix<R>)>);

/// `sum_s conj(psi_js) psi_as` of the band `j` of `ket` and every band `a` of `bands` at the points
/// `first..first + width` (real and imaginary parts, `width x bands`).
fn pair_block<R: MolecularReal>(
    ket: &Bands<R>,
    bands: &Bands<R>,
    j: usize,
    (first, width): (usize, usize),
) -> (DMatrix<R>, DMatrix<R>) {
    let m = bands.0[0].0.ncols();
    let mut re = DMatrix::<R>::zeros(width, m);
    let mut im = DMatrix::<R>::zeros(width, m);
    for ((kr, ki), (pr, pi)) in ket.0.iter().zip(&bands.0) {
        for a in 0..m {
            for g in 0..width {
                let (xr, xi) = (kr[(first + g, j)], ki[(first + g, j)]);
                re[(g, a)] += xr * pr[(first + g, a)] + xi * pi[(first + g, a)];
                im[(g, a)] += xr * pi[(first + g, a)] - xi * pr[(first + g, a)];
            }
        }
    }
    (re, im)
}

/// The partner orbitals of a block's pairs when they are not the block's own bands: the bands at
/// a ket point of the mesh, their occupations and the weight of that point.
pub(super) type Partner<R> = (Bands<R>, Vec<R>, R);

/// The smallest eigenvalue of the metric of a crystal's fit that is kept, relative to the largest.
pub(super) const FIT_FLOOR: f64 = 1e-4;

/// The same floor for the grid-free metric of the Gamma fit, which carries no quadrature noise.
pub(super) const METRIC_FLOOR: f64 = 1e-6;

/// The grid points handled at once by the streamed sums.
const CHUNK: usize = 1024;

impl<R: MolecularReal> Solid<R> {
    /// Whether the exact exchange of this solid is the density fit.
    pub(super) fn fit_active(&self) -> bool {
        self.fit.is_some()
    }

    /// The potentials of the auxiliary functions at the points under the kernel of `omega` and
    /// the inverse of their metric, built once per kernel.
    pub(super) fn fit_tables(&self, omega: f64) -> Result<Arc<Tables<R>>> {
        let fit = self
            .fit
            .as_ref()
            .ok_or_else(|| invalid("the basis asks for no density fit"))?;
        let key = omega.to_bits();
        {
            let held = fit.tables.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, t)) = held.iter().find(|(k, _)| *k == key) {
                return Ok(t.clone());
            }
        }
        let _stage = self
            .ctx
            .stage("exact-exchange factors (periodic density fit)");
        let es = self.exchange_es(omega);
        let (n, naux) = (self.grid.len(), fit.orbitals.len());
        let _memory = self.ctx.reserve(4 * naux * n * std::mem::size_of::<R>())?;
        let phi = self.lattice_potentials(es, fit)?;
        let phi_w = column_scaled(&phi, &self.weight);
        let metric = {
            let _metric = self.ctx.stage("fit: metric");
            let (_, numbers) = fit.short(&self.ctx, es.fit_alpha())?;
            let radials = fit.radials(&self.ctx)?;
            symmetrized(
                es.fit_metric(
                    &self.grid,
                    radials,
                    &fit.aux,
                    numbers,
                    &fit.centers,
                    None,
                    None,
                )
                .metric,
            )
        };
        let kept_metric = metric.clone();
        let local = if fit.local {
            super::ri_local::local_blocks(&metric, &fit.atom, self.grid.rules.len())?
        } else {
            vec![]
        };
        let (root, inverse) = if fit.local {
            (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0))
        } else {
            // Nearly dependent auxiliary functions have eigenvalues at the noise of the
            // three-center quadratures, and a mode kept at its small eigenvalue carries
            // `t^2 / lambda` of the energy: the fit keeps the modes above a floor.
            let root = inverse_root_above(metric, R::constant(METRIC_FLOOR))?;
            let inverse = real_product(&root, &root.transpose());
            (root, inverse)
        };
        let tables = Arc::new(Tables {
            metric: kept_metric,
            phi,
            phi_w,
            root,
            inverse,
            local,
        });
        let mut held = fit.tables.lock().unwrap_or_else(|e| e.into_inner());
        held.push((key, tables.clone()));
        Ok(tables)
    }

    /// The potential of every auxiliary function of the crystal under the kernel of `es`, at
    /// the points: the lattice sum of the potential of the Gaussian-compensated density (short
    /// ranged, its cell mean removed) and the reciprocal sum of what was taken out.
    fn lattice_potentials(&self, es: &Electrostatics<R>, fit: &Fit<R>) -> Result<DMatrix<R>> {
        let _stage = self.ctx.stage("fit: lattice potentials");
        let (potentials, numbers) = fit.short(&self.ctx, es.fit_alpha())?;
        let gamma = [KPoint {
            fraction: [0.; 3],
            weight: 1.,
        }];
        let mut phi = {
            let mut sums =
                bloch::build_orbitals_values::<R>(&self.ctx, potentials, &self.grid, &gamma)?;
            sums.swap_remove(0).re
        };
        phi += es.fit_reciprocal(&fit.aux, numbers, &fit.centers, None).0;
        let mut row = 0;
        for atom in 0..fit.centers.len() {
            let species = fit.aux.species_index(atom);
            for (function, held) in fit
                .aux
                .species_of(atom)
                .functions
                .iter()
                .zip(&numbers[species])
            {
                if function.l == 0 {
                    let shift = es.fit_constant(held);
                    for v in phi.row_mut(row).iter_mut() {
                        *v += shift;
                    }
                }
                row += 2 * function.l + 1;
            }
        }
        Ok(phi)
    }

    /// [`Self::lattice_potentials`] and the metric at the wave vector `q` off the zone centre:
    /// the potentials (real and imaginary parts) and the Hermitian metric.
    #[allow(clippy::type_complexity)]
    pub(super) fn wave_potentials(
        &self,
        es: &Electrostatics<R>,
        q: [f64; 3],
    ) -> Result<((DMatrix<R>, DMatrix<R>), (DMatrix<R>, DMatrix<R>))> {
        let fit = self
            .fit
            .as_ref()
            .ok_or_else(|| invalid("the basis asks for no density fit"))?;
        let (potentials, numbers) = fit.short(&self.ctx, es.fit_alpha())?;
        let point = [KPoint {
            fraction: q,
            weight: 1.,
        }];
        let (mut re, mut im) = {
            let _stage = self.ctx.stage("fit: lattice potentials");
            let mut sums =
                bloch::build_orbitals_values::<R>(&self.ctx, potentials, &self.grid, &point)?;
            let value = sums.swap_remove(0);
            let im = value
                .im
                .unwrap_or_else(|| DMatrix::zeros(value.re.nrows(), value.re.ncols()));
            (value.re, im)
        };
        let (a, b) = es.fit_reciprocal(&fit.aux, numbers, &fit.centers, Some(q));
        re += a;
        if let Some(b) = b {
            im += b;
        }
        let _stage = self.ctx.stage("fit: metric");
        let radials = fit.radials(&self.ctx)?;
        let metric = es.fit_metric(
            &self.grid,
            radials,
            &fit.aux,
            numbers,
            &fit.centers,
            Some(q),
            None,
        );
        let half = R::constant(0.5);
        let a = symmetrized(metric.metric);
        let b = metric
            .imaginary
            .map(|m| (&m - m.transpose()) * half)
            .unwrap_or_else(|| DMatrix::zeros(a.nrows(), a.ncols()));
        Ok(((re, im), (a, b)))
    }

    /// The terms of the pairs of the wave vector `q` off the zone centre that follow from the grid
    /// functions `R_P` (`r_sum`) and the weights `Gamma` of the metric, added to `terms`: the
    /// density weight and, with the motion of the potentials and of the metric, the forces and the
    /// strain derivative.
    #[allow(clippy::type_complexity)]
    pub(super) fn wave_motion(
        &self,
        (es, q): (&Electrostatics<R>, [f64; 3]),
        phi_w: (&DMatrix<R>, &DMatrix<R>),
        (r_sum, gamma): ((DMatrix<R>, DMatrix<R>), (DMatrix<R>, DMatrix<R>)),
        stress: bool,
        terms: &mut Terms<R>,
    ) -> Result<()> {
        let fit = self
            .fit
            .as_ref()
            .ok_or_else(|| invalid("the basis asks for no density fit"))?;
        let n = self.grid.len();
        let (potentials, numbers) = fit.short(&self.ctx, es.fit_alpha())?;
        let radials = fit.radials(&self.ctx)?;
        for g in 0..n {
            if self.weight[g] > R::ZERO {
                for p in 0..phi_w.0.nrows() {
                    terms.density[g] += (phi_w.0[(p, g)] * r_sum.0[(p, g)]
                        + phi_w.1[(p, g)] * r_sum.1[(p, g)])
                        / self.weight[g];
                }
            }
        }
        let metric = {
            let _stage = self.ctx.stage("fit: metric derivative");
            es.fit_metric(
                &self.grid,
                radials,
                &fit.aux,
                numbers,
                &fit.centers,
                Some(q),
                Some((&gamma.0, Some(&gamma.1))),
            )
        };
        let points: Vec<(usize, R)> = (0..n).map(|g| (g, R::ONE)).collect();
        let (direct, images) = {
            let _stage = self.ctx.stage("fit: motion, images of the potentials");
            super::ri_virial::image_motion(
                &self.grid,
                potentials,
                &self.weight,
                (&r_sum.0, Some((&r_sum.1, q))),
                &points,
            )
        };
        let (reciprocal, lattice) = {
            let _stage = self.ctx.stage("fit: motion, reciprocal potentials");
            es.fit_potential_motion(
                &self.grid,
                &fit.aux,
                numbers,
                (&r_sum.0, Some((&r_sum.1, q))),
                &points,
                &self.weight,
                stress,
            )
        };
        for (atom, to) in terms.direct.iter_mut().enumerate() {
            for k in 0..3 {
                to[k] += direct[atom][k] + reciprocal[atom][k] + metric.forces[atom][k];
            }
        }
        if stress {
            for i in 0..3 {
                for j in 0..3 {
                    terms.direct_virial[i][j] += images[i][j] + lattice[i][j] + metric.virial[i][j];
                }
            }
        }
        Ok(())
    }

    /// The exchange operator of one block by the density fit (not yet on the basis), added to
    /// `op`: `-f sum_j n_j sum_P conj(B^P_ja) B^P_jb` with `B = R^T T`.
    pub(super) fn fit_exchange_block(
        &self,
        tables: &Tables<R>,
        bands: &Bands<R>,
        (occupation, used): (&[R], &[usize]),
        (fraction, degeneracy): (R, R),
        op: &mut Matrix<R>,
    ) {
        let m = bands.0[0].0.ncols();
        let n = bands.0[0].0.nrows();
        let root_t = tables.root.transpose();
        for &j in used {
            let nj = occupation[j] / degeneracy;
            let (re, im) = pair_block(bands, bands, j, (0, n));
            let bre = real_product(&root_t, &real_product(&tables.phi_w, &re));
            let bim = real_product(&root_t, &real_product(&tables.phi_w, &im));
            let bre_t = bre.transpose();
            let bim_t = bim.transpose();
            let gre = real_product(&bre_t, &bre) + real_product(&bim_t, &bim);
            let gim = real_product(&bre_t, &bim) - real_product(&bim_t, &bre);
            for a in 0..m {
                for b in 0..m {
                    op[(a, b)] +=
                        Complex::new(-fraction * nj * gre[(a, b)], -fraction * nj * gim[(a, b)]);
                }
            }
        }
    }

    /// [`Self::exchange_terms`] by the density fit. With `E = 1/2 sum gamma_ji [2 (rho|K rho~) -
    /// (rho~|K rho~)]` (`rho~ = sum_P c^P chi_P` the fit at its optimum, `gamma_ji = -f f_i n_j`)
    /// every term is a sum over the auxiliary functions of grid functions that no pair potential
    /// enters: `R_P = sum gamma Re[conj(rho) c^P]`, `S_P = sum gamma Re[conj(rho~) c^P] = sum_Q
    /// Gamma_PQ chi_Q`. The action on a band uses the fitted potential; the weights of the
    /// partition see `sum_P (Phi_P R_P + chi_P K R_P - Phi_P S_P)`; the motion of the kernel is
    /// `sum_P (2 R_P - S_P) d K chi_P`; the motion of the auxiliary function is
    /// `-sum_P d chi_P . K (R_P - S_P)` (`direct`, the point's own motion included).
    pub(super) fn fit_terms(
        &self,
        state: &State<R>,
        sweep: Option<&Symmetric>,
        stress: bool,
    ) -> Result<Terms<R>> {
        if self.fit_is_local() {
            return self.fit_local_terms(state, sweep, stress);
        }
        if self.fit_on_mesh() {
            return self.fit_terms_mesh(state, stress);
        }
        let blocks: Vec<(Bands<R>, Vec<R>)> = state
            .coefficients
            .iter()
            .enumerate()
            .map(|(b, c)| {
                let used = self.used_bands(&state.occupations[b]);
                let cu = DMatrix::from_fn(c.nrows(), used.len(), |a, i| c[(a, used[i])]);
                let occ = used.iter().map(|&i| state.occupations[b][i]).collect();
                (Bands(vec![self.bloch_k(0).value.bands(&cu)]), occ)
            })
            .collect();
        self.fit_terms_of(
            &blocks,
            (
                state.exchange_fraction,
                state.exchange_omega,
                state.degeneracy,
            ),
            sweep,
            stress,
        )
    }

    /// [`Self::fit_terms`] of the bands in use of every block (`Bands` of the used columns and
    /// their occupations; the action has one entry per spin component of every block).
    pub(super) fn fit_terms_of(
        &self,
        blocks: &[(Bands<R>, Vec<R>)],
        kernel: (f64, f64, f64),
        sweep: Option<&Symmetric>,
        stress: bool,
    ) -> Result<Terms<R>> {
        self.fit_terms_weighted(blocks, None, kernel, None, sweep, stress)
    }

    /// [`Self::fit_terms_of`] of the blocks of a k mesh at its Gamma wave vector: block `b` is the
    /// bands of one k-point with the weight `mesh.0[b]`, the pairs of each block are its own
    /// (`partners` when they are the orbitals of its ket point instead, see [`super::ri_mesh`]),
    /// and `mesh.1` is the isolated-hole constant of the mesh (its supercell's Madelung
    /// potential) and its strain derivative. Without `mesh` it is the Gamma-point fit.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn fit_terms_weighted(
        &self,
        blocks: &[(Bands<R>, Vec<R>)],
        partners: Option<&[Partner<R>]>,
        (fraction, omega, degeneracy): (f64, f64, f64),
        mesh: Option<(&[R], (f64, [[f64; 3]; 3]))>,
        sweep: Option<&Symmetric>,
        stress: bool,
    ) -> Result<Terms<R>> {
        let n = self.grid.len();
        let frac = R::constant(fraction);
        let degeneracy = R::constant(degeneracy);
        let es = self.exchange_es(omega);
        let tables = self.fit_tables(omega)?;
        let naux = tables.phi.nrows();
        let (vm, vir1) = if omega > 0. {
            (0., [[0.; 3]; 3])
        } else if let Some((_, hole)) = &mesh {
            *hole
        } else {
            madelung(&self.grid.cell, &self.es.gvectors)
        };
        let mut density = vec![R::ZERO; n];
        let mut virial = [[R::ZERO; 3]; 3];
        let mut action = vec![];
        // `R_P` summed over the blocks, and the weights of the fit coefficients `Gamma`.
        let mut r_sum = DMatrix::<R>::zeros(naux, n);
        let mut gamma_pq = DMatrix::<R>::zeros(naux, naux);
        for (block, (bands, occ)) in blocks.iter().enumerate() {
            let nu = occ.len();
            // The weight of the k-point of a mesh block (one for the Gamma fit): its pairs enter
            // the energy with the square, the action on its bands with the weight of the partner.
            let wk = mesh.as_ref().map_or(R::ONE, |(w, _)| w[block]);
            // The orbitals `j` of the pairs, their occupations and the weight of their k-point.
            let (ket, ket_occ, wkp) = match partners {
                Some(p) => (&p[block].0, &p[block].1, p[block].2),
                None => (bands, occ, wk),
            };
            let nk = ket_occ.len();
            // The fit coefficients of every pair of used bands.
            let mut cre = Vec::with_capacity(nk);
            let mut cim = Vec::with_capacity(nk);
            for ji in 0..nk {
                let (re, im) = pair_block(ket, bands, ji, (0, n));
                cre.push(real_product(
                    &tables.inverse,
                    &real_product(&tables.phi_w, &re),
                ));
                cim.push(real_product(
                    &tables.inverse,
                    &real_product(&tables.phi_w, &im),
                ));
            }
            let parts = bands.0.len();
            let mut ar = vec![DMatrix::<R>::zeros(n, nu); parts];
            let mut ai = vec![DMatrix::<R>::zeros(n, nu); parts];
            // The potential of an isolated hole (band `j` of the block): a constant v_M per unit
            // overlap of the band.
            let mut hole = |j: usize, ar: &mut [DMatrix<R>], ai: &mut [DMatrix<R>]| {
                let nj = occ[j] / degeneracy;
                let weight = frac * R::constant(vm) * nj;
                for g in 0..n {
                    let mut norm = R::ZERO;
                    for (s, (pr, pi)) in bands.0.iter().enumerate() {
                        ar[s][(g, j)] += weight * pr[(g, j)];
                        ai[s][(g, j)] += weight * pi[(g, j)];
                        norm += pr[(g, j)] * pr[(g, j)] + pi[(g, j)] * pi[(g, j)];
                    }
                    density[g] += occ[j] * weight * norm * wk;
                }
                if stress {
                    for p in 0..3 {
                        for q in 0..3 {
                            virial[p][q] += frac * occ[j] * nj * R::constant(vir1[p][q]) * wk;
                        }
                    }
                }
            };
            for ji in 0..nk {
                let nj = ket_occ[ji] / degeneracy;
                // gamma_ji over the bands i.
                let weights: Vec<R> = occ.iter().map(|&fi| -frac * fi * nj * wk * wkp).collect();
                let scaled_re = column_scaled(&cre[ji], &weights);
                let scaled_im = column_scaled(&cim[ji], &weights);
                gamma_pq += real_product(&scaled_re, &cre[ji].transpose())
                    + real_product(&scaled_im, &cim[ji].transpose());
                for first in (0..n).step_by(CHUNK) {
                    let width = CHUNK.min(n - first);
                    let (re, im) = pair_block(ket, bands, ji, (first, width));
                    // `rho_ji` over the bands i of this chunk: `width x nu`.
                    let phi_chunk = tables.phi.columns(first, width).transpose();
                    let vre = real_product(&phi_chunk, &cre[ji]);
                    let vim = real_product(&phi_chunk, &cim[ji]);
                    for (s, (pr, pi)) in ket.0.iter().enumerate() {
                        for g in 0..width {
                            let (xr, xi) = (pr[(first + g, ji)], pi[(first + g, ji)]);
                            for i in 0..nu {
                                // A_i += -f n_j psi_j V~_ji.
                                let (yr, yi) = (vre[(g, i)], vim[(g, i)]);
                                ar[s][(first + g, i)] -= frac * nj * wkp * (xr * yr - xi * yi);
                                ai[s][(first + g, i)] -= frac * nj * wkp * (xr * yi + xi * yr);
                            }
                        }
                    }
                    let block = real_product(&scaled_re, &re.transpose())
                        + real_product(&scaled_im, &im.transpose());
                    let mut view = r_sum.columns_mut(first, width);
                    view += block;
                }
                if partners.is_none() {
                    hole(ji, &mut ar, &mut ai);
                }
            }
            if partners.is_some() {
                for i in 0..nu {
                    hole(i, &mut ar, &mut ai);
                }
            }
            action.extend(ar.into_iter().zip(ai));
        }
        self.fit_finish(
            &tables,
            es,
            (r_sum, gamma_pq),
            (action, None),
            (density, virial),
            sweep,
            stress,
        )
    }

    /// The terms that follow from the grid functions `R_P` (`r_sum`, `naux x points`) and the
    /// weights `Gamma` of the metric (`gamma_pq`: `S_P = sum_Q Gamma_PQ chi_Q`) of a fit, whatever
    /// the coefficients they were summed from, on top of the action and the weight terms the caller
    /// has.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fit_finish(
        &self,
        tables: &Tables<R>,
        es: &Electrostatics<R>,
        (r_sum, gamma_pq): (DMatrix<R>, DMatrix<R>),
        (mut action, ao): (Vec<(DMatrix<R>, DMatrix<R>)>, Option<Vec<DMatrix<R>>>),
        (mut density, virial): (Vec<R>, [[R; 3]; 3]),
        sweep: Option<&Symmetric>,
        stress: bool,
    ) -> Result<Terms<R>> {
        let n = self.grid.len();
        let atoms = self.grid.rules.len();
        let naux = tables.phi.nrows();
        let mut field = vec![vec![[R::ZERO; 3]; n]; atoms];
        let fit = self.fit.as_ref().expect("the fit is active");
        let gamma_pq = if tables.local.is_empty() {
            gamma_pq + floor_coupling(tables, &r_sum)?
        } else {
            gamma_pq
        };
        let (_, numbers) = fit.short(&self.ctx, es.fit_alpha())?;
        let from_metric = {
            let _stage = self.ctx.stage("fit: metric derivative");
            let radials = fit.radials(&self.ctx)?;
            es.fit_metric(
                &self.grid,
                radials,
                &fit.aux,
                numbers,
                &fit.centers,
                None,
                Some((&gamma_pq, None)),
            )
        };
        // The points the sums run over, each with the size of its orbit (the sweep's irreducible
        // points, whose group average completes the sums; every point otherwise).
        let points: Vec<(usize, R)> = match sweep {
            Some(s) => s
                .irr
                .iter()
                .zip(&s.mult)
                .map(|(&p, &m)| (p as usize, R::constant(m)))
                .collect(),
            None => (0..n).map(|g| (g, R::ONE)).collect(),
        };
        // `u_P = R_P` weights the motion of the potentials (the metric does not move on the
        // grid, so nothing weights the motion of the auxiliary functions themselves).
        let u = r_sum;
        for &(g, _) in &points {
            for p in 0..naux {
                density[g] += tables.phi[(p, g)] * u[(p, g)];
            }
        }
        let (mut direct, images) = {
            let _stage = self.ctx.stage("fit: motion, images of the potentials");
            let (potentials, _) = fit.short(&self.ctx, es.fit_alpha())?;
            super::ri_virial::image_motion(
                &self.grid,
                potentials,
                &self.weight,
                (&u, None),
                &points,
            )
        };
        let (reciprocal, lattice) = {
            let _stage = self.ctx.stage("fit: motion, reciprocal potentials");
            es.fit_potential_motion(
                &self.grid,
                &fit.aux,
                numbers,
                (&u, None),
                &points,
                &self.weight,
                stress,
            )
        };
        for (atom, to) in direct.iter_mut().enumerate() {
            for k in 0..3 {
                to[k] += reciprocal[atom][k] + from_metric.forces[atom][k];
            }
        }
        let mut direct_virial = [[R::ZERO; 3]; 3];
        if stress {
            for i in 0..3 {
                for j in 0..3 {
                    direct_virial[i][j] = images[i][j] + lattice[i][j] + from_metric.virial[i][j];
                }
            }
        }
        // Only the rows of the sweep are read; the others stay zero like the exact route's.
        if let Some(s) = sweep {
            let mut keep = vec![false; n];
            for &p in &s.irr {
                keep[p as usize] = true;
            }
            for g in 0..n {
                if !keep[g] {
                    density[g] = R::ZERO;
                    for f in field.iter_mut() {
                        f[g] = [R::ZERO; 3];
                    }
                    for (ar, ai) in action.iter_mut() {
                        ar.row_mut(g).fill(R::ZERO);
                        ai.row_mut(g).fill(R::ZERO);
                    }
                }
            }
        }
        Ok(Terms {
            action,
            density,
            field,
            virial,
            direct,
            direct_virial,
            ao,
            ao_im: None,
        })
    }

    /// The mean of the Hartree map and its adjoint (the potentials of the exact route) of every
    /// row of `rho`, the two maps timed apart; with `sweep` at its irreducible points only (the
    /// other columns are zero).
    pub(super) fn mean_many(
        &self,
        es: &Electrostatics<R>,
        rho: &DMatrix<R>,
        sweep: Option<&Symmetric>,
    ) -> Result<DMatrix<R>> {
        let (v, u) = {
            let _maps = self.ctx.stage("fit: lattice potentials");
            // Every batch of densities is held through one pass over the points when the memory
            // budget has room for them, one at a time otherwise.
            let (np, n) = rho.shape();
            let batch = es.batch_of(n, np);
            let more = np.div_ceil(batch).saturating_sub(1);
            let held = self.ctx.reserve(more * es.batch_bytes(&self.grid, batch));
            let together = if held.is_ok() { usize::MAX } else { 1 };
            es.maps_many(&self.grid, rho, sweep, (true, true), together)?
        };
        let half = R::constant(0.5);
        let Some(sweep) = sweep else {
            return Ok((v + u) * half);
        };
        let mut out = v * half;
        for &g in &sweep.irr {
            let g = g as usize;
            for p in 0..out.nrows() {
                out[(p, g)] += u[(p, g)] * half;
            }
        }
        Ok(out)
    }
}
