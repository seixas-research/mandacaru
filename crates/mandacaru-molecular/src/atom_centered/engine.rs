//! The atom-centered engine of an all-electron numerical-orbital basis: the basis on the molecular
//! grid, the one-body matrices by quadrature (the nuclear attraction against the exact `-Z/r`),
//! the Hartree and exchange-correlation matrices of a density matrix, and the two-electron pair
//! matrix. Matrices are in the basis of the atomic orbitals unless a method says otherwise.
use super::{
    grid::{Grid, Level},
    hartree,
    screened::Screened,
};
use mandacaru_basis::{zora_kernel, zora_source, AtomPotential, Basis, RadialMemo};
use mandacaru_math::{
    gemm::quadrature_product_in,
    projection::{long_sum, Series},
    Buffer, Context, Real, Reservation, Result,
};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use rayon::prelude::*;

pub struct Engine<R: GridReal> {
    pub grid: Grid<R>,
    /// The orbitals at the points: `m x points`.
    pub phi: DMatrix<R>,
    /// The gradients of the orbitals, one `m x points` matrix per axis.
    pub dphi: [DMatrix<R>; 3],
    pub lmax: usize,
    pub numbers: Vec<u8>,
    /// The nuclear charge of each atom: the atomic number, zero for a ghost atom.
    pub charges: Vec<f64>,
    /// The atoms' free-atom potentials of the atomic ZORA kinetic operator (empty: nonrelativistic).
    pub zora: Vec<Option<std::sync::Arc<AtomPotential>>>,
    /// Unconditional free-atom effective potentials per non-ghost atom (for SAP initial guesses).
    pub atomic_potential: Vec<Option<std::sync::Arc<AtomPotential>>>,
    /// Whether molecular SCF should seed its initial orbitals from SAP (`T + V_SAP`) instead of `H_core`.
    pub(crate) sap_guess: std::sync::atomic::AtomicBool,
    /// The ZORA kernel `1 / (1 - V / 2c^2)` at the points (empty: nonrelativistic).
    pub kernel: Vec<R>,
    /// The error-function kernels asked for so far, by the bits of their range-separation parameter.
    kernels: std::sync::Mutex<Vec<(u64, std::sync::Arc<Screened<R>>)>>,
    /// The short-range two-electron factors built from them (held by the caller's scalar type).
    pub factors: std::sync::Mutex<Vec<(u64, std::sync::Arc<dyn std::any::Any + Send + Sync>)>>,
    /// The `(atom, l, m)` of each orbital: what the point-group representation on the basis reads.
    pub(super) layout: Vec<(usize, usize, i32)>,
    /// The point group of the molecule on this grid, built once on request
    /// ([`Self::enable_group`]); `None` inside when the grid keeps no operation but the identity.
    pub(super) group: std::sync::OnceLock<Option<super::groups::Wedge<R>>>,
    /// Whether the density, the Hartree and the exchange-correlation matrices are swept over the
    /// wedge of the group (off by default: every number of an ungrouped run is unchanged).
    pub(super) group_on: std::sync::atomic::AtomicBool,
    /// Whether a sweep has run on the wedge since the group was last turned on or off: what the
    /// run log states of an SCF (a density that is not invariant is swept whole).
    pub(super) group_swept: std::sync::atomic::AtomicBool,
    /// The calculation's context: its device takes the matrix products over the grid points.
    context: Context,
    _memory: Reservation,
}

/// The superposed free-atom potential at `p`.
pub(crate) fn zora_potential(
    potentials: &[Option<std::sync::Arc<AtomPotential>>],
    centers: &[[f64; 3]],
    p: [f64; 3],
) -> f64 {
    potentials
        .iter()
        .zip(centers)
        .filter_map(|(v, c)| v.as_ref().map(|v| zora_source(v, p, *c).0))
        .sum()
}

pub(crate) fn column_scaled<R: Real>(phi: &DMatrix<R>, factor: &[R]) -> DMatrix<R> {
    let mut out = phi.clone();
    for (mut column, f) in out.column_iter_mut().zip(factor) {
        column *= *f;
    }
    out
}

impl<R: GridReal> Engine<R> {
    /// The engine of `basis` on the grid of `levels` (one per atom).
    pub fn new(
        ctx: &Context,
        basis: &Basis,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
    ) -> Result<Self> {
        Self::new_oriented(ctx, basis, numbers, centers, levels, false)
    }

    /// [`Self::new`] with the angular rules turned into the frame of the molecule's point group
    /// when `oriented` holds (`frame::symmetric_frame`): a molecule off the Cartesian axes then
    /// keeps its whole group on the grid, and every quantity stays in the lab axes. A molecule
    /// whose group is already aligned, or that has none, gets the grid of [`Self::new`].
    pub fn new_oriented(
        ctx: &Context,
        basis: &Basis,
        numbers: &[u8],
        centers: &[[f64; 3]],
        levels: &[Level],
        oriented: bool,
    ) -> Result<Self> {
        let frame = if oriented {
            crate::point_group::PointGroup::of(centers, numbers, super::groups::GROUP_TOLERANCE, 0)
                .ok()
                .and_then(|group| super::frame::symmetric_frame(&group.operations))
        } else {
            None
        };
        let grid = Grid::<R>::new_in_frame(ctx, numbers, centers, levels, frame.as_ref())?;
        let lmax = super::grid::multipole_cutoff(levels);
        let (m, n) = (basis.orbitals.len(), grid.len());
        let _stage = ctx.stage("atom-centered basis values");
        let _memory = ctx.reserve(4 * m * n * std::mem::size_of::<R>())?;
        // Every column (one grid point) is written in place: the four tables are the only copy,
        // so the peak of the setup is the reservation above and not twice of it.
        let mut phi = DMatrix::<R>::zeros(m, n);
        let mut dphi = [
            DMatrix::<R>::zeros(m, n),
            DMatrix::<R>::zeros(m, n),
            DMatrix::<R>::zeros(m, n),
        ];
        if m > 0 {
            let atom_shells =
                mandacaru_basis::shell::group_by_atom(&basis.orbitals, centers.len(), centers);
            let [dx, dy, dz] = &mut dphi;
            phi.as_mut_slice()
                .par_chunks_mut(m)
                .zip(dx.as_mut_slice().par_chunks_mut(m))
                .zip(dy.as_mut_slice().par_chunks_mut(m))
                .zip(dz.as_mut_slice().par_chunks_mut(m))
                .enumerate()
                .for_each(|(g, (((value, gx), gy), gz))| {
                    let point = grid.points[g];
                    let mut memo = RadialMemo::<R>::default();
                    for shells in &atom_shells {
                        let d2: f64 = (0..3).map(|i| (point[i] - shells.center[i]).powi(2)).sum();
                        if d2 > shells.max_radius * shells.max_radius {
                            continue;
                        }
                        shells.evaluate_into(
                            &basis.orbitals,
                            point,
                            d2,
                            true,
                            &mut memo,
                            |k, v| {
                                value[k] = v[0];
                                gx[k] = v[1];
                                gy[k] = v[2];
                                gz[k] = v[3];
                            },
                        );
                    }
                });
        }
        let zora = basis.zora.clone();
        let kernel = if zora.is_empty() {
            vec![]
        } else {
            grid.points
                .par_iter()
                .map(|p| R::constant(zora_kernel(zora_potential(&zora, &grid.centers, *p))))
                .collect()
        };
        Ok(Self {
            grid,
            phi,
            dphi,
            lmax,
            numbers: numbers.to_vec(),
            charges: numbers.iter().map(|&z| f64::from(z)).collect(),
            zora,
            atomic_potential: basis.atomic_potential.clone(),
            sap_guess: std::sync::atomic::AtomicBool::new(false),
            kernel,
            kernels: Default::default(),
            factors: Default::default(),
            layout: basis.orbitals.iter().map(|o| (o.atom, o.l, o.m)).collect(),
            group: std::sync::OnceLock::new(),
            group_on: std::sync::atomic::AtomicBool::new(false),
            group_swept: std::sync::atomic::AtomicBool::new(false),
            context: ctx.clone(),
            _memory,
        })
    }
    /// The engine with other nuclear charges (a ghost atom has none).
    pub fn with_charges(mut self, charges: Vec<f64>) -> Self {
        debug_assert_eq!(charges.len(), self.numbers.len());
        self.charges = charges;
        self
    }

    pub(crate) fn group_enabled(&self) -> bool {
        self.group_on.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn set_group_enabled(&self, on: bool) {
        self.group_on
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Enable or disable the Superposition of Atomic Potentials (`T + V_SAP`) initial SCF guess.
    pub fn set_sap_guess(&self, on: bool) {
        self.sap_guess
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn sap_guess_enabled(&self) -> bool {
        self.sap_guess.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// AO-basis Superposition of Atomic Potentials Fock matrix `T + V_SAP` (`None` if no
    /// free-atom potentials are stored on this engine).
    pub fn sap_fock(&self) -> Option<DMatrix<R>> {
        if self.atomic_potential.is_empty() {
            return None;
        }
        let v_sap: Vec<R> = self
            .grid
            .points
            .par_iter()
            .map(|p| {
                R::constant(zora_potential(
                    &self.atomic_potential,
                    &self.grid.centers,
                    *p,
                ))
            })
            .collect();
        Some(self.kinetic() + self.matrix_of(&v_sap))
    }
    /// What the calculation's memory budget still holds.
    pub(super) fn free_bytes(&self) -> usize {
        self.context.free_budget_bytes()
    }
    /// A reservation against the calculation's memory budget.
    pub(super) fn reserve(&self, bytes: usize) -> Result<Reservation> {
        self.context.reserve(bytes)
    }
    pub fn m(&self) -> usize {
        self.phi.nrows()
    }
    /// `a b` on the context's device when its shape rule sends it there, else on the host.
    fn product(&self, a: &DMatrix<R>, b: &DMatrix<R>) -> DMatrix<R> {
        quadrature_product_in(&self.context, a, b)
    }
    /// `int f phi_a phi_b` for a function `f` at the points.
    pub fn matrix_of(&self, f: &[R]) -> DMatrix<R> {
        let weighted: Vec<R> = f
            .iter()
            .zip(&self.grid.weight)
            .map(|(f, w)| *f * *w)
            .collect();
        self.product(&column_scaled(&self.phi, &weighted), &self.phi.transpose())
    }
    pub fn overlap(&self) -> DMatrix<R> {
        self.matrix_of(&vec![R::ONE; self.grid.len()])
    }
    /// `1/2 int grad phi_a . grad phi_b` (the plain kinetic operator, whatever the relativity).
    pub fn kinetic_plain(&self) -> DMatrix<R> {
        self.kinetic_with(None)
    }
    /// The kinetic matrix: `1/2 int k grad phi_a . grad phi_b` with the atomic ZORA kernel `k` of
    /// a scalar-relativistic basis, the plain `1/2 int grad phi_a . grad phi_b` otherwise.
    pub fn kinetic(&self) -> DMatrix<R> {
        self.kinetic_with((!self.kernel.is_empty()).then_some(self.kernel.as_slice()))
    }
    fn kinetic_with(&self, kernel: Option<&[R]>) -> DMatrix<R> {
        let n = self.grid.len();
        let half: Vec<R> = match kernel {
            None => self
                .grid
                .weight
                .iter()
                .map(|w| *w * R::constant(0.5))
                .collect(),
            Some(k) => self
                .grid
                .weight
                .iter()
                .zip(k)
                .map(|(w, k)| *w * *k * R::constant(0.5))
                .collect(),
        };
        let mut t = DMatrix::<R>::zeros(self.m(), self.m());
        for a in 0..3 {
            t += self.product(
                &column_scaled(&self.dphi[a], &half),
                &self.dphi[a].transpose(),
            );
        }
        debug_assert_eq!(half.len(), n);
        t
    }
    /// `int k^2 / (4 c^2) grad phi_a . grad phi_b`, the operator of the scaled-ZORA correction
    /// (`None` for a nonrelativistic basis).
    pub fn zora_scaling(&self) -> Option<DMatrix<R>> {
        if self.kernel.is_empty() {
            return None;
        }
        let kernel: Vec<R> = self
            .kernel
            .iter()
            .map(|k| *k * *k * R::constant(1. / mandacaru_basis::TWO_C2))
            .collect();
        Some(self.kinetic_with(Some(&kernel)))
    }
    /// The gradient `grad_x V_b` of each atom's free-atom potential at point `g` (empty when the
    /// basis is nonrelativistic).
    pub fn zora_gradients(&self, g: usize) -> Vec<[f64; 3]> {
        if self.kernel.is_empty() {
            return vec![];
        }
        let p = self.grid.points[g];
        self.zora
            .iter()
            .zip(&self.grid.centers)
            .map(|(v, c)| v.as_ref().map_or([0.; 3], |v| zora_source(v, p, *c).1))
            .collect()
    }
    /// The potential of the bare nuclei at the points.
    pub fn nuclear_potential(&self) -> Vec<R> {
        self.grid
            .points
            .par_iter()
            .map(|p| {
                let v: f64 = self
                    .grid
                    .centers
                    .iter()
                    .zip(&self.charges)
                    .map(|(c, &z)| {
                        let d = ((0..3).map(|k| (p[k] - c[k]).powi(2)).sum::<f64>()).sqrt();
                        -z / d
                    })
                    .sum();
                R::constant(v)
            })
            .collect()
    }
    pub fn nuclear_attraction(&self) -> DMatrix<R> {
        self.matrix_of(&self.nuclear_potential())
    }
    /// The density `sum_ab D_ab phi_a phi_b` at the points.
    pub fn density(&self, d: &DMatrix<R>) -> Vec<R> {
        if let Some(wedge) = self.symmetric_wedge(std::slice::from_ref(d)) {
            return self.density_in(wedge, d);
        }
        let c = self.product(d, &self.phi);
        (0..self.grid.len())
            .map(|g| c.column(g).dot(&self.phi.column(g)))
            .collect()
    }
    /// The Hartree potential of `rho` at the points.
    pub fn hartree_potential(&self, rho: &[R]) -> Result<Vec<R>> {
        let mut out = vec![R::ZERO; rho.len()];
        hartree::potentials(&self.grid, self.lmax, rho, 1, &mut out)?;
        Ok(out)
    }
    /// The Hartree potential whose matrix is the derivative of the discrete Hartree energy: the
    /// mean of the potential of the multipole map and of its adjoint.
    pub fn hartree_symmetric(&self, rho: &[R]) -> Result<(Vec<R>, Vec<R>)> {
        self.hartree_symmetric_with(rho, None)
    }
    /// [`Self::hartree_symmetric`] of the short-range interaction `erfc(w r) / r` when
    /// `screened` is given.
    pub fn hartree_symmetric_with(
        &self,
        rho: &[R],
        screened: Option<&Screened<R>>,
    ) -> Result<(Vec<R>, Vec<R>)> {
        let mut v = vec![R::ZERO; rho.len()];
        hartree::potentials_with(&self.grid, self.lmax, rho, 1, &mut v, screened)?;
        let u = hartree::adjoint_potential_with(&self.grid, self.lmax, rho, screened)?;
        let half = R::constant(0.5);
        let mean = v.iter().zip(&u).map(|(v, u)| half * (*v + *u)).collect();
        Ok((v, mean))
    }
    /// `(E_H, J)` of the total density matrix `d`: `E_H = 1/2 int rho v_H`.
    pub fn coulomb(&self, d: &DMatrix<R>) -> Result<(R, DMatrix<R>)> {
        let wedge = self.symmetric_wedge(std::slice::from_ref(d));
        if let Some(wedge) = wedge {
            // The potential is needed at one point of each orbit only (its matrix and its energy
            // are sums over the wedge with the orbit weights); the adjoint field is the whole
            // grid's, taken at those points.
            let rho = self.density_in(wedge, d);
            let v = hartree::potentials_at(&self.grid, self.lmax, &rho, &wedge.rep)?;
            let u = self.adjoint_in(wedge, &rho)?;
            let half = R::constant(0.5);
            let mut mean = vec![R::ZERO; rho.len()];
            let mut energy = Series::<R>::new();
            for (q, &p) in wedge.rep.iter().enumerate() {
                mean[p] = half * (v[q] + u[p]);
                energy.add(rho[p] * v[q] * wedge.orbit_weight[q]);
            }
            return Ok((energy.value() * half, self.matrix_in(wedge, &mean)));
        }
        let rho = match wedge {
            Some(wedge) => self.density_in(wedge, d),
            None => self.density(d),
        };
        let (v, mean) = self.hartree_symmetric(&rho)?;
        let energy = long_sum(
            rho.iter()
                .zip(&v)
                .zip(&self.grid.weight)
                .map(|((r, v), w)| *r * *v * *w),
        ) * R::constant(0.5);
        let matrix = match wedge {
            Some(wedge) => self.matrix_in(wedge, &mean),
            None => self.matrix_of(&mean),
        };
        Ok((energy, matrix))
    }
    /// The pair matrix `(ab|cd)` of the orbitals `C^T phi` (the columns of `c` are the
    /// orbitals in this basis, normally the orthonormal frame), packed as `Eri::Packed` reads it:
    /// entry `pair(pair(a, c), pair(b, d))` is `(a c | b d)`. Each pair density's Hartree
    /// potential is formed once and contracted with every pair density.
    pub fn pair_matrix(&self, ctx: &Context, c: &DMatrix<R>) -> Result<Buffer<R>> {
        self.pair_matrix_with(ctx, c, None)
    }
    /// The error-function kernel of range-separation parameter `omega`, built once.
    pub fn kernel(&self, omega: f64) -> std::sync::Arc<Screened<R>> {
        let mut held = self.kernels.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, kernel)) = held.iter().find(|(bits, _)| *bits == omega.to_bits()) {
            return kernel.clone();
        }
        let cast: Vec<super::radial::Radial<R>> =
            self.grid.atoms.iter().map(|a| a.radial.cast()).collect();
        let radials: Vec<_> = cast.iter().collect();
        let kernel = std::sync::Arc::new(Screened::new(&radials, self.lmax, omega));
        held.push((omega.to_bits(), kernel.clone()));
        kernel
    }
    /// [`Self::pair_matrix`] of the short-range interaction `erfc(w r) / r` when `screened` is given.
    pub fn pair_matrix_with(
        &self,
        ctx: &Context,
        c: &DMatrix<R>,
        screened: Option<&Screened<R>>,
    ) -> Result<Buffer<R>> {
        if let Some(values) = self.pair_matrix_wedge(ctx, c, screened)? {
            return Ok(values);
        }
        let m = c.ncols();
        let n = self.grid.len();
        let orbitals = self.product(&c.transpose(), &self.phi);
        let pairs: Vec<(usize, usize)> =
            (0..m).flat_map(|p| (0..=p).map(move |q| (p, q))).collect();
        let npair = pairs.len();
        let block = 16usize.min(npair);
        let _work = ctx.reserve(4 * block * n * std::mem::size_of::<R>())?;
        let density_of = |first: usize, count: usize| -> Vec<R> {
            let mut rho = vec![R::ZERO; count * n];
            for (k, &(p, q)) in pairs[first..first + count].iter().enumerate() {
                for g in 0..n {
                    rho[k * n + g] = orbitals[(p, g)] * orbitals[(q, g)];
                }
            }
            rho
        };
        let mut full = DMatrix::<R>::zeros(npair, npair);
        let mut potential = vec![R::ZERO; block * n];
        for first in (0..npair).step_by(block) {
            let count = block.min(npair - first);
            let rho = density_of(first, count);
            hartree::potentials_with(
                &self.grid,
                self.lmax,
                &rho,
                count,
                &mut potential[..count * n],
                screened,
            )?;
            let mut weighted = DMatrix::<R>::zeros(n, count);
            for k in 0..count {
                for g in 0..n {
                    weighted[(g, k)] = potential[k * n + g] * self.grid.weight[g];
                }
            }
            for second in (0..npair).step_by(block) {
                let other = block.min(npair - second);
                let rho2 = DMatrix::from_column_slice(n, other, &density_of(second, other));
                let part = self.product(&rho2.transpose(), &weighted);
                for i in 0..other {
                    for j in 0..count {
                        full[(second + i, first + j)] = part[(i, j)];
                    }
                }
            }
        }
        let half = R::constant(0.5);
        let mut values = ctx.allocate::<R>(npair * (npair + 1) / 2)?;
        for a in 0..npair {
            for b in 0..=a {
                values.as_mut_slice()[a * (a + 1) / 2 + b] = half * (full[(a, b)] + full[(b, a)]);
            }
        }
        Ok(values)
    }
}
