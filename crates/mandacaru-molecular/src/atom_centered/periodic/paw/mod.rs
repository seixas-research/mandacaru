//! Periodic `PAW-NAO` (Projector Augmented Waves on atom-centered radial-Lebedev grids) for
//! 3D bulk crystals, 2D layers, and 1D chains: energy, analytic forces, and analytic stress.
//!
//! Float64 only (any float32 request is refused by name).

pub mod electrostatics;
pub mod gradient;
pub mod spheres;

use self::{
    electrostatics::PawElectrostatics,
    spheres::{build_projections, build_v_sr},
};
use super::{
    bloch::{Bloch, BlochTable, Cx, CHUNK},
    ewald::Electrostatics,
    grid::PeriodicGrid,
    lattice::{mesh_with, Cell, KPoint},
    solid::{hermitian, Options, Output, ScfRow, StateBlocks},
};
use crate::{
    atom_centered::{gradient::xc_fields_with, grid::Level},
    invalid,
};
use mandacaru_basis::{Basis, Orbital, Radial};
use mandacaru_math::{
    linalg::eigen, smearing::fermi_gapped, spline::Cubic, storage::Precision, Context, Result,
};
use mandacaru_paw::{
    atom_terms::{self, AtomTerms},
    basis_recipe::Recipe,
    data::Species,
    onecenter_dataset::exact_terms_refusal,
    onecenter_terms::vanderbilt_inverse_in,
    onecenter_xc::{lattice_sphere_rule, linearization_reason},
    pair_tables::layout,
    record::PawDataset,
};
use mandacaru_periodic::{setup::ions::LocalPotential, sphere_xc::XcRemainder};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
use num_complex::Complex64;
use rayon::prelude::*;
use std::sync::Arc;

/// Input specification for a periodic `PAW-NAO` calculation.
#[derive(Clone, Debug)]
pub struct PawCrystalProblem {
    pub numbers: Vec<u8>,
    /// Atomic positions in Bohr.
    pub positions: Vec<[f64; 3]>,
    /// Lattice vectors, one per row (Bohr).
    pub cell: [[f64; 3]; 3],
    /// Unique species datasets.
    pub datasets: Vec<Arc<PawDataset>>,
    /// Species index per atom (`atoms_species[a] < datasets.len()`).
    pub atoms_species: Vec<usize>,
    /// Unfiltered PAO basis recipe per species.
    pub recipes: Vec<Recipe>,
    /// Atom-centered integration level (`0`, `1`, or `2`; default `2`).
    pub integration_level: u8,
    /// Shared periodic SCF options (functional, k-mesh, isolated axes, smearing, magnetism, etc.).
    pub options: Options,
}

/// Exact one-center XC sphere for one species, invariant under the crystal's lattice point group.
pub(crate) struct CrystalXcSphere {
    remainder: XcRemainder<f64>,
    /// `T[x, a]` carrying raw real-harmonic projector blocks to the dual evaluator layout.
    transform: DMatrix<f64>,
}

impl CrystalXcSphere {
    fn build(
        ctx: &Context,
        record: &PawDataset,
        functional: &str,
        rule: Option<&mandacaru_paw::onecenter_xc::AngularRule>,
    ) -> Result<Option<Self>> {
        if exact_terms_refusal(record, &format!("Z={}", record.atomic_number)).is_some() {
            return Ok(None);
        }
        if linearization_reason(functional)?.is_some() {
            return Ok(None);
        }
        let dual_species = Species::from_dataset_in::<f64>(ctx, record, false, None)?;
        let real = layout(&atom_terms::view(&dual_species));
        let n = real.len();
        if dual_species
            .channels
            .iter()
            .enumerate()
            .any(|(c, a)| dual_species.channels.iter().skip(c + 1).any(|b| a.l == b.l))
        {
            return Ok(None);
        }
        let mut transform = DMatrix::<f64>::zeros(n, n);
        for (x, q) in real.iter().enumerate() {
            let inverse = vanderbilt_inverse_in::<f64>(record, q.l)?
                .ok_or_else(|| invalid("a dataset channel has no Vanderbilt matrix"))?;
            for (a, p) in real.iter().enumerate() {
                if p.channel != q.channel || p.m != q.m {
                    continue;
                }
                transform[(x, a)] = inverse[(p.radial, q.radial)];
            }
        }
        let remainder = XcRemainder::new(ctx, &dual_species, functional, rule)?;
        Ok(Some(Self {
            remainder,
            transform,
        }))
    }

    /// Returns `(E_xc_rem, [O_xc_s])` for the atom's spin-channel projected density matrices.
    pub(crate) fn evaluate(
        &self,
        ctx: &Context,
        d_raw: &[DMatrix<f64>],
    ) -> Result<(f64, Vec<DMatrix<f64>>)> {
        let d_dual: Vec<DMatrix<f64>> = d_raw
            .iter()
            .map(|p| &self.transform * p * self.transform.transpose())
            .collect();
        let (energy, pots) = self.remainder.evaluate(ctx, &d_dual)?;
        let ops = pots
            .iter()
            .map(|v| self.transform.transpose() * v * &self.transform)
            .collect();
        Ok((energy, ops))
    }
}

/// Smooth core fields (`n~_c`, `grad n~_c`, `tau~_c`) superposed on `PeriodicGrid`.
pub(crate) struct PawCrystalCore {
    pub rho: Vec<f64>,
    pub grho: [Vec<f64>; 3],
    pub tau: Vec<f64>,
    pub has_density: bool,
    pub has_tau: bool,
    pub relativistic_exchange: bool,
}

/// Prebuilt periodic `PAW-NAO` system ready for SCF, forces, and stress (float64 only).
pub struct PawCrystal {
    pub(crate) ctx: Context,
    pub(crate) basis: Basis,
    pub(crate) grid: PeriodicGrid<f64>,
    pub(crate) kpoints: Vec<KPoint>,
    pub(crate) bloch: BlochTable<f64>,
    pub(crate) es: Electrostatics<f64>,
    pub(crate) datasets: Vec<Arc<PawDataset>>,
    pub(crate) species: Vec<Species>,
    pub(crate) atoms_species: Vec<usize>,
    pub(crate) terms: Vec<AtomTerms<f64>>,
    /// Per-species reference projected density matrix `D0` (raw projector layout).
    pub(crate) reference_d: Vec<DMatrix<f64>>,
    /// Per-species exact one-center Hartree gating (`true` = active).
    pub(crate) exact_hartree: Vec<bool>,
    pub(crate) xc_spheres: Vec<Option<CrystalXcSphere>>,
    /// Lowdin orthogonalizer `X(k) = S(k)^(-1/2)` per k-point.
    pub(crate) lowdin: Vec<DMatrix<Complex64>>,
    /// Full PAW overlap matrix `S(k) = S_smooth(k) + sum_a P_a(k) Q_a P_a(k)^+` per k-point.
    pub(crate) paw_overlap: Vec<DMatrix<Complex64>>,
    pub(crate) kinetic: Vec<DMatrix<Complex64>>,
    pub(crate) v_sr_k: Vec<DMatrix<Complex64>>,
    /// `projections[k][atom]` is `m x p_a` complex matrix `<chi_k | p_a>`.
    pub(crate) projections: Vec<Vec<DMatrix<Complex64>>>,
    pub(crate) core: PawCrystalCore,
    pub(crate) elec: PawElectrostatics,
    pub(crate) functional: String,
    pub(crate) n_electrons: f64,
    pub(crate) integration_level: u8,
}

/// Converged state of a periodic `PAW-NAO` calculation, holding everything needed for analytic
/// forces and stress without rerunning SCF.
#[derive(Clone)]
pub struct PawCrystalState {
    pub(crate) channels: usize,
    /// `[ch * nk + k]` MO coefficients (`m x m`).
    pub(crate) coefficients: Vec<DMatrix<Complex64>>,
    /// `[ch * nk + k]` band occupations (including spin degeneracy `degeneracy`).
    pub(crate) occupations: Vec<Vec<f64>>,
    /// `[ch * nk + k]` band eigenvalues (Hartree).
    pub(crate) eigenvalues: Vec<Vec<f64>>,
    /// Total smooth valence density on `PeriodicGrid`.
    pub(crate) rho: Vec<f64>,
    /// Symmetrized smooth Hartree potential on `PeriodicGrid`.
    pub(crate) hartree: Vec<f64>,
    /// Periodic compensation potential `V_H^per[n^]` on `PeriodicGrid`.
    pub(crate) comp_potential: Vec<f64>,
    /// XC potentials per spin channel on `PeriodicGrid`.
    pub(crate) scalar: Vec<Vec<f64>>,
    pub(crate) vector: Vec<[Vec<f64>; 3]>,
    pub(crate) tau_slope: Vec<Vec<f64>>,
    pub(crate) energy_density: Vec<f64>,
    /// Converged compensation moments `Q[ch]`.
    pub(crate) q_moments: Vec<f64>,
    /// Converged projector-space operators `O^a_s` (`operators[atom][ch]`, `p_a x p_a` real).
    pub(crate) projector_operators: Vec<Vec<DMatrix<f64>>>,
}

/// Refuse float32 on any PAW-NAO periodic path.
pub fn check_precision(precision: Precision) -> Result<()> {
    if precision == Precision::Float32 {
        return Err(mandacaru_math::Error::Unsupported(
            "PAW-NAO does not support float32 precision: use precision=\"float64\"".into(),
        ));
    }
    Ok(())
}

/// Build the unfiltered PAO `Basis` for a periodic PAW-NAO crystal.
fn build_paw_basis(
    ctx: &Context,
    numbers: &[u8],
    positions: &[[f64; 3]],
    datasets: &[Arc<PawDataset>],
    atoms_species: &[usize],
    recipes: &[Recipe],
) -> Result<(Basis, f64)> {
    let mut species_shells = Vec::with_capacity(datasets.len());
    let mut max_reach = 0.0_f64;
    for (ds, recipe) in datasets.iter().zip(recipes) {
        let (shells, _) = mandacaru_paw::basis_recipe::species(ctx, ds, recipe)?;
        let mut splines = Vec::with_capacity(shells.len());
        for sh in shells {
            let r_last = sh.r.last().copied().unwrap_or(0.0);
            max_reach = max_reach.max(r_last);
            let r_buf = ctx.copy_slice(&sh.r)?;
            let v_buf = ctx.copy_slice(&sh.values)?;
            let cubic = Arc::new(Cubic::new_in::<f64>(ctx, r_buf, v_buf)?);
            splines.push((sh.l, cubic));
        }
        species_shells.push(splines);
    }
    let mut orbitals = Vec::new();
    for (a, &s) in atoms_species.iter().enumerate() {
        if s >= datasets.len() || datasets[s].atomic_number != u32::from(numbers[a]) {
            return Err(invalid(
                "PAW-NAO crystal dataset atomic numbers disagree with geometry",
            ));
        }
        let center = positions[a];
        for (l, cubic) in &species_shells[s] {
            for m in -(*l as i32)..=(*l as i32) {
                orbitals.push(Orbital {
                    atom: a,
                    l: *l,
                    m,
                    center,
                    radial: Radial::Tabulated(cubic.clone()),
                });
            }
        }
    }
    let basis = Basis::from_orbitals(ctx, orbitals)?;
    Ok((basis, max_reach))
}

/// Build the reference projected density matrix `D0` (`p_a x p_a` real symmetric) in the species'
/// projector layout.
fn build_reference_d(species: &Species, terms: &AtomTerms<f64>) -> DMatrix<f64> {
    let np = terms.projectors.len();
    let mut d0 = DMatrix::<f64>::zeros(np, np);
    for (i, a) in terms.projectors.iter().enumerate() {
        for (j, b) in terms.projectors.iter().enumerate() {
            if a.channel == b.channel && a.m == b.m {
                d0[(i, j)] = species.channels[a.channel].reference[(a.radial, b.radial)];
            }
        }
    }
    d0
}

/// Superpose smooth core density, gradient, and kinetic energy density on `PeriodicGrid`.
fn build_smooth_core(
    grid: &PeriodicGrid<f64>,
    species: &[Species],
    atoms_species: &[usize],
    datasets: &[Arc<PawDataset>],
    need_grad: bool,
    need_tau: bool,
) -> PawCrystalCore {
    let n = grid.len();
    let cell = &grid.cell;
    let has_density = atoms_species.iter().any(|&s| {
        datasets[s].nlcc.applied
            && species[s]
                .xc_core
                .values
                .as_slice()
                .iter()
                .any(|&v| v != 0.0)
    });
    let has_tau = need_tau
        && atoms_species.iter().any(|&s| {
            datasets[s].nlcc.applied
                && species[s]
                    .xc_core_tau
                    .values
                    .as_slice()
                    .iter()
                    .any(|&v| v != 0.0)
        });
    let relativistic_exchange = atoms_species
        .iter()
        .any(|&s| species[s].relativistic_exchange);

    if !has_density && !has_tau {
        return PawCrystalCore {
            rho: vec![],
            grho: std::array::from_fn(|_| vec![]),
            tau: vec![],
            has_density: false,
            has_tau: false,
            relativistic_exchange,
        };
    }

    let core_reach: Vec<f64> = atoms_species
        .iter()
        .map(|&s| {
            if datasets[s].nlcc.applied {
                let r1 = species[s]
                    .xc_core
                    .knots
                    .as_slice()
                    .last()
                    .copied()
                    .unwrap_or(0.0);
                let r2 = if has_tau {
                    species[s]
                        .xc_core_tau
                        .knots
                        .as_slice()
                        .last()
                        .copied()
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                r1.max(r2)
            } else {
                0.0
            }
        })
        .collect();

    let mut rho = vec![0.0_f64; n];
    let mut grho: [Vec<f64>; 3] = if need_grad && has_density {
        std::array::from_fn(|_| vec![0.0_f64; n])
    } else {
        std::array::from_fn(|_| vec![])
    };
    let mut tau = if has_tau { vec![0.0_f64; n] } else { vec![] };

    let per_pt: Vec<(f64, [f64; 3], f64)> = (0..n)
        .into_par_iter()
        .map(|g| {
            let p = grid.points[g];
            let mut r_val = 0.0;
            let mut gr = [0.0; 3];
            let mut t_val = 0.0;
            for (a, &s) in atoms_species.iter().enumerate() {
                let reach = core_reach[a];
                if reach <= 0.0 {
                    continue;
                }
                let center = grid.rules[a].center;
                let delta = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                for t in cell.translations_around(delta, reach) {
                    let y = [
                        delta[0] - t.vector[0],
                        delta[1] - t.vector[1],
                        delta[2] - t.vector[2],
                    ];
                    let d = (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt();
                    if d <= reach {
                        if has_density {
                            let (v, dv) = species[s].xc_core.value_slope_regular(d, 0);
                            if v > 0.0 {
                                r_val += v;
                            }
                            if need_grad && d > 1e-14 && v > 0.0 {
                                let scale = dv / d;
                                gr[0] += scale * y[0];
                                gr[1] += scale * y[1];
                                gr[2] += scale * y[2];
                            }
                        }
                        if has_tau {
                            let (tv, _) = species[s].xc_core_tau.value_slope_regular(d, 0);
                            if tv > 0.0 {
                                t_val += tv;
                            }
                        }
                    }
                }
            }
            (r_val, gr, t_val)
        })
        .collect();

    for (g, (rv, gv, tv)) in per_pt.into_iter().enumerate() {
        rho[g] = rv;
        if need_grad && has_density {
            grho[0][g] = gv[0];
            grho[1][g] = gv[1];
            grho[2][g] = gv[2];
        }
        if has_tau {
            tau[g] = tv;
        }
    }

    PawCrystalCore {
        rho,
        grho,
        tau,
        has_density,
        has_tau,
        relativistic_exchange,
    }
}

/// Superpose datasets' free-atom smooth valence densities on `PeriodicGrid` for the initial guess.
fn superposed_initial_density(
    ctx: &Context,
    grid: &PeriodicGrid<f64>,
    datasets: &[Arc<PawDataset>],
    atoms_species: &[usize],
    weights: &[f64],
) -> Result<Vec<f64>> {
    let splines: Vec<(Cubic, f64)> = datasets
        .iter()
        .map(|ds| {
            let r = ds.r.as_slice();
            let v = ds.valence_density.as_slice();
            let peak = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let support = v
                .iter()
                .rposition(|x| x.abs() > 1e-12 * peak)
                .map_or(0.0, |i| r[i]);
            let cubic = Cubic::new_in::<f64>(ctx, ctx.copy_slice(r)?, ctx.copy_slice(v)?)?;
            Ok((cubic, support))
        })
        .collect::<Result<_>>()?;
    let cell = &grid.cell;
    let n = grid.len();
    let rho: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|g| {
            let p = grid.points[g];
            let mut sum = 0.0;
            for (a, &s) in atoms_species.iter().enumerate() {
                let w = weights[a];
                let reach = splines[s].1;
                if w == 0.0 || reach <= 0.0 {
                    continue;
                }
                let center = grid.rules[a].center;
                let delta = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                for t in cell.translations_around(delta, reach) {
                    let y = [
                        delta[0] - t.vector[0],
                        delta[1] - t.vector[1],
                        delta[2] - t.vector[2],
                    ];
                    let d = (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt();
                    if d <= reach {
                        let v = splines[s].0.value_slope_regular(d, 0).0;
                        if v > 0.0 {
                            sum += w * v;
                        }
                    }
                }
            }
            sum
        })
        .collect();
    Ok(rho)
}

/// Lowdin symmetric orthogonalizer `S^(-1/2)` of a Hermitian overlap matrix.
fn lowdin_inverse_sqrt(s: &DMatrix<Complex64>) -> Result<DMatrix<Complex64>> {
    let m = s.nrows();
    let (vals, vecs) = eigen(s.clone())?;
    let mut scaled = DMatrix::<Complex64>::zeros(m, m);
    for j in 0..m {
        if vals[j] <= 1e-10 {
            return Err(invalid(format!(
                "PAW-NAO overlap matrix is not positive definite (min eigenvalue = {:.3e})",
                vals[j]
            )));
        }
        let inv_sqrt = 1.0 / vals[j].sqrt();
        for i in 0..m {
            scaled[(i, j)] = vecs[(i, j)] * inv_sqrt;
        }
    }
    Ok(hermitian(&(scaled * vecs.adjoint())))
}

/// Build smooth overlap `S~(k)` and smooth kinetic `T~(k)` on `PeriodicGrid` via `BlochTable`.
fn build_smooth_overlap_kinetic(
    grid: &PeriodicGrid<f64>,
    bloch: &BlochTable<f64>,
    nk: usize,
    m: usize,
) -> (Vec<DMatrix<Complex64>>, Vec<DMatrix<Complex64>>) {
    let n = grid.len();
    let all_ks: Vec<usize> = (0..nk).collect();
    let parts: Vec<(Vec<DMatrix<Complex64>>, Vec<DMatrix<Complex64>>)> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map_init(
            || {
                (
                    Vec::<Bloch<f64>>::new(),
                    Vec::<(usize, [f64; 4])>::with_capacity(m),
                )
            },
            |(bufs, scratch), ci| {
                let first = ci * CHUNK;
                let end = (first + CHUNK).min(n);
                let slice: Vec<usize> = (first..end).collect();
                let w: Vec<f64> = slice.iter().map(|&g| grid.weight[g]).collect();
                let hw: Vec<f64> = w.iter().map(|&x| 0.5 * x).collect();
                bloch.eval_k_subset(grid, &slice, &all_ks, true, bufs, scratch);
                let mut s_loc = Vec::with_capacity(nk);
                let mut t_loc = Vec::with_capacity(nk);
                for buf in bufs.iter().take(nk) {
                    s_loc.push(Cx::cross(&buf.value, &buf.value, &w));
                    let mut tk = Cx::cross(&buf.gradient[0], &buf.gradient[0], &hw);
                    tk += Cx::cross(&buf.gradient[1], &buf.gradient[1], &hw);
                    tk += Cx::cross(&buf.gradient[2], &buf.gradient[2], &hw);
                    t_loc.push(tk);
                }
                (s_loc, t_loc)
            },
        )
        .collect();
    let mut s_all: Vec<DMatrix<Complex64>> = (0..nk).map(|_| DMatrix::zeros(m, m)).collect();
    let mut t_all: Vec<DMatrix<Complex64>> = (0..nk).map(|_| DMatrix::zeros(m, m)).collect();
    for (s_loc, t_loc) in parts {
        for k in 0..nk {
            s_all[k] += &s_loc[k];
            t_all[k] += &t_loc[k];
        }
    }
    for k in 0..nk {
        s_all[k] = hermitian(&s_all[k]);
        t_all[k] = hermitian(&t_all[k]);
    }
    (s_all, t_all)
}

impl PawCrystal {
    /// Build a periodic `PAW-NAO` crystal from `problem` (float64 only).
    pub fn build(ctx: &Context, problem: &PawCrystalProblem) -> Result<Self> {
        let options = &problem.options;
        if options.spinor {
            return Err(mandacaru_math::Error::Unsupported(
                "spinor/noncollinear periodic PAW-NAO is not implemented yet".into(),
            ));
        }
        let def = mandacaru_models::functional(&options.functional)?;
        if def.screened_exchange.is_some()
            || def.double_hybrid.is_some()
            || def.nonlocal_b.is_some()
        {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "periodic PAW-NAO currently supports semilocal functionals (LDA/GGA/meta-GGA), not '{}'",
                options.functional
            )));
        }
        if (0..3).any(|i| options.isolated[i] && options.mesh[i] != 1) {
            return Err(invalid(
                "a direction that is not periodic has one k-point: give 1 in kpts there",
            ));
        }

        let atoms = problem.numbers.len();
        if atoms == 0 || problem.positions.len() != atoms || problem.atoms_species.len() != atoms {
            return Err(invalid("PAW-NAO crystal atom arrays disagree"));
        }

        // 1. Build unfiltered PAO basis and resolve cell (handling 1D chains / 2D layers).
        let (basis, max_reach) = build_paw_basis(
            ctx,
            &problem.numbers,
            &problem.positions,
            &problem.datasets,
            &problem.atoms_species,
            &problem.recipes,
        )?;
        let raw_cell = Cell::new(problem.cell)?.with_isolated(options.isolated)?;
        let cell = raw_cell.resolved(&problem.positions, max_reach)?;

        // 2. Build atom-centered PeriodicGrid, k-point mesh, BlochTable, and Electrostatics (with Z = 0).
        let levels: Vec<Level> = problem
            .numbers
            .iter()
            .map(|&z| Level::preset(problem.integration_level, z))
            .collect::<Result<_>>()?;
        let grid = PeriodicGrid::<f64>::new(&cell, &problem.numbers, &problem.positions, &levels)?;
        let kpoints = mesh_with(options.mesh, options.shifted)?;
        let bloch = BlochTable::<f64>::new(&basis.orbitals, &grid, &kpoints);
        let lmax = levels.iter().map(|l| l.lmax).max().unwrap_or(10);
        let zero_charges = vec![0.0_f64; atoms];
        let es = Electrostatics::<f64>::new(&grid, lmax, &zero_charges)?;
        es.attach_context(ctx);

        // 3. Build PAW species, one-center terms, exact XC spheres (lattice-invariant angular rule).
        let lattice_mat = Matrix3::from_columns(&[
            Vector3::from(cell.a[0]),
            Vector3::from(cell.a[1]),
            Vector3::from(cell.a[2]),
        ]);
        let sphere_rule = lattice_sphere_rule(ctx, &lattice_mat)?;
        let mut species = Vec::with_capacity(problem.datasets.len());
        let mut terms = Vec::with_capacity(problem.datasets.len());
        let mut reference_d = Vec::with_capacity(problem.datasets.len());
        let mut exact_hartree = Vec::with_capacity(problem.datasets.len());
        let mut xc_spheres = Vec::with_capacity(problem.datasets.len());
        for ds in &problem.datasets {
            let sp = Species::from_dataset_in::<f64>(ctx, ds, true, Some(&options.functional))?;
            let at_terms = atom_terms::build(ctx, &sp)?;
            let d0 = build_reference_d(&sp, &at_terms);
            let ok_h = exact_terms_refusal(ds, &format!("Z={}", ds.atomic_number)).is_none();
            let xc_sp = CrystalXcSphere::build(ctx, ds, &options.functional, sphere_rule.as_ref())?;
            species.push(sp);
            terms.push(at_terms);
            reference_d.push(d0);
            exact_hartree.push(ok_h);
            xc_spheres.push(xc_sp);
        }

        let potentials: Vec<LocalPotential> = problem
            .atoms_species
            .iter()
            .map(|&s| LocalPotential::from_dataset(ctx, &problem.datasets[s]))
            .collect::<Result<_>>()?;

        let valence_sum: f64 = problem
            .atoms_species
            .iter()
            .map(|&s| problem.datasets[s].valence_charge)
            .sum();
        let n_electrons = valence_sum - options.charge;
        if n_electrons <= 0.0 {
            return Err(invalid("PAW-NAO crystal must have positive electron count"));
        }

        // 4. Smooth overlap, smooth kinetic, projector overlaps, PAW overlap, Lowdin X(k), V_sr(k).
        let m = basis.orbitals.len();
        let nk = kpoints.len();
        let (smooth_overlap, kinetic) = build_smooth_overlap_kinetic(&grid, &bloch, nk, m);
        let projections = build_projections(
            ctx,
            &basis,
            &cell,
            &problem.positions,
            &kpoints,
            &species,
            &problem.atoms_species,
            &terms,
        )?;
        let mut paw_overlap = smooth_overlap.clone();
        for k in 0..nk {
            for (a, &s) in problem.atoms_species.iter().enumerate() {
                let p_mat = &projections[k][a];
                if p_mat.ncols() == 0 {
                    continue;
                }
                let q_mat = terms[s].overlap.map(|x| Complex64::new(x, 0.0));
                paw_overlap[k] += p_mat * q_mat * p_mat.adjoint();
            }
            paw_overlap[k] = hermitian(&paw_overlap[k]);
        }
        let lowdin: Vec<DMatrix<Complex64>> = paw_overlap
            .iter()
            .map(lowdin_inverse_sqrt)
            .collect::<Result<_>>()?;

        let v_sr_k = build_v_sr(
            ctx,
            &basis,
            &cell,
            &problem.positions,
            &kpoints,
            &potentials,
        )?;

        // 5. Smooth core fields & periodic PAW electrostatics.
        let kind = def.semilocal;
        let core = build_smooth_core(
            &grid,
            &species,
            &problem.atoms_species,
            &problem.datasets,
            kind.gradient(),
            kind.meta(),
        );
        let elec = PawElectrostatics::build(
            ctx,
            &grid,
            &es,
            &problem.datasets,
            &species,
            &problem.atoms_species,
            &terms,
            potentials,
            options.charge,
        )?;

        Ok(Self {
            ctx: ctx.clone(),
            basis,
            grid,
            kpoints,
            bloch,
            es,
            datasets: problem.datasets.clone(),
            species,
            atoms_species: problem.atoms_species.clone(),
            terms,
            reference_d,
            exact_hartree,
            xc_spheres,
            lowdin,
            paw_overlap,
            kinetic,
            v_sr_k,
            projections,
            core,
            elec,
            functional: options.functional.clone(),
            n_electrons,
            integration_level: problem.integration_level,
        })
    }

    /// Project a per-channel grid potential `(scalar, vector, tau_slope)` — and optionally a
    /// spin-independent damping potential `extra_scalar` — onto Bloch matrices in one pass.
    #[allow(clippy::too_many_arguments)]
    fn project_grid_potential(
        &self,
        scalar: &[Vec<f64>],
        vector: &[[Vec<f64>; 3]],
        tau_slope: &[Vec<f64>],
        extra_scalar: Option<&[f64]>,
        channels: usize,
        gradient: bool,
        meta: bool,
    ) -> (Vec<DMatrix<Complex64>>, Option<Vec<DMatrix<Complex64>>>) {
        let nk = self.kpoints.len();
        let m = self.basis.orbitals.len();
        let n = self.grid.len();
        let need_grad = gradient || meta;
        let all_ks: Vec<usize> = (0..nk).collect();
        let blocks = channels * nk;
        let has_extra = extra_scalar.is_some();

        let parts: Vec<(Vec<DMatrix<Complex64>>, Option<Vec<DMatrix<Complex64>>>)> = (0..n
            .div_ceil(CHUNK))
            .into_par_iter()
            .map_init(
                || {
                    (
                        Vec::<Bloch<f64>>::new(),
                        Vec::<(usize, [f64; 4])>::with_capacity(m),
                    )
                },
                |(bufs, scratch), ci| {
                    let first = ci * CHUNK;
                    let end = (first + CHUNK).min(n);
                    let slice: Vec<usize> = (first..end).collect();
                    let count = slice.len();
                    self.bloch
                        .eval_k_subset(&self.grid, &slice, &all_ks, need_grad, bufs, scratch);
                    let mut loc: Vec<DMatrix<Complex64>> =
                        (0..blocks).map(|_| DMatrix::zeros(m, m)).collect();
                    let mut ws = vec![0.0_f64; count];
                    let mut wv: [Vec<f64>; 3] = if gradient {
                        std::array::from_fn(|_| vec![0.0_f64; count])
                    } else {
                        std::array::from_fn(|_| vec![])
                    };
                    let mut wt = if meta { vec![0.0_f64; count] } else { vec![] };
                    for ch in 0..channels {
                        for i in 0..count {
                            let g = first + i;
                            let w = self.grid.weight[g];
                            ws[i] = w * scalar[ch][g];
                            if gradient {
                                wv[0][i] = w * vector[ch][0][g];
                                wv[1][i] = w * vector[ch][1][g];
                                wv[2][i] = w * vector[ch][2][g];
                            }
                            if meta {
                                wt[i] = 0.5 * w * tau_slope[ch][g];
                            }
                        }
                        for k in 0..nk {
                            let bl = &bufs[k];
                            let mut mat = Cx::cross(&bl.value, &bl.value, &ws);
                            if gradient {
                                let combined =
                                    Cx::combine_slices(&bl.gradient, [&wv[0], &wv[1], &wv[2]]);
                                let g_part = Cx::cross(&bl.value, &combined, &vec![1.0; count]);
                                mat += &g_part + g_part.adjoint();
                            }
                            if meta {
                                for a in 0..3 {
                                    mat += Cx::cross(&bl.gradient[a], &bl.gradient[a], &wt);
                                }
                            }
                            loc[ch * nk + k] = mat;
                        }
                    }
                    let extra_loc = extra_scalar.map(|ex| {
                        let mut we = vec![0.0_f64; count];
                        for i in 0..count {
                            let g = first + i;
                            we[i] = self.grid.weight[g] * ex[g];
                        }
                        (0..nk)
                            .map(|k| Cx::cross(&bufs[k].value, &bufs[k].value, &we))
                            .collect::<Vec<_>>()
                    });
                    (loc, extra_loc)
                },
            )
            .collect();

        let mut out: Vec<DMatrix<Complex64>> = (0..blocks).map(|_| DMatrix::zeros(m, m)).collect();
        let mut extra_out: Option<Vec<DMatrix<Complex64>>> =
            has_extra.then(|| (0..nk).map(|_| DMatrix::zeros(m, m)).collect());
        for (part, ex_part) in parts {
            for b in 0..blocks {
                out[b] += &part[b];
            }
            if let (Some(dst), Some(src)) = (&mut extra_out, ex_part) {
                for k in 0..nk {
                    dst[k] += &src[k];
                }
            }
        }
        for mat in &mut out {
            *mat = hermitian(mat);
        }
        if let Some(ex) = &mut extra_out {
            for mat in ex {
                *mat = hermitian(mat);
            }
        }
        (out, extra_out)
    }

    /// Evaluate smooth densities `(rho_c, grho_c, tau_c)` on `PeriodicGrid` from MO coefficients
    /// and occupations.
    #[allow(clippy::type_complexity)]
    fn evaluate_smooth_density(
        &self,
        coefficients: &[DMatrix<Complex64>],
        occupations: &[Vec<f64>],
        channels: usize,
        gradient: bool,
        meta: bool,
    ) -> (Vec<Vec<f64>>, Vec<[Vec<f64>; 3]>, Vec<Vec<f64>>) {
        let nk = self.kpoints.len();
        let m = self.basis.orbitals.len();
        let n = self.grid.len();
        let need_grad = gradient || meta;
        let all_ks: Vec<usize> = (0..nk).collect();

        // Pre-pack active occupied columns per block.
        let mut active: Vec<(usize, usize, DMatrix<Complex64>, Vec<f64>)> = Vec::new();
        for ch in 0..channels {
            for k in 0..nk {
                let b = ch * nk + k;
                let wk = self.kpoints[k].weight;
                let used: Vec<usize> = (0..m)
                    .filter(|&i| occupations[b][i].abs() > 1e-14)
                    .collect();
                if used.is_empty() {
                    continue;
                }
                let c = DMatrix::from_fn(m, used.len(), |mu, i| coefficients[b][(mu, used[i])]);
                let wf: Vec<f64> = used.iter().map(|&i| wk * occupations[b][i]).collect();
                active.push((k, ch, c, wf));
            }
        }

        let chunks: Vec<(Vec<Vec<f64>>, Vec<[Vec<f64>; 3]>, Vec<Vec<f64>>)> = (0..n
            .div_ceil(CHUNK))
            .into_par_iter()
            .map_init(
                || {
                    (
                        Vec::<Bloch<f64>>::new(),
                        Vec::<(usize, [f64; 4])>::with_capacity(m),
                    )
                },
                |(bufs, scratch), ci| {
                    let first = ci * CHUNK;
                    let end = (first + CHUNK).min(n);
                    let slice: Vec<usize> = (first..end).collect();
                    let count = slice.len();
                    self.bloch
                        .eval_k_subset(&self.grid, &slice, &all_ks, need_grad, bufs, scratch);
                    let mut rc: Vec<Vec<f64>> = (0..channels).map(|_| vec![0.0; count]).collect();
                    let mut gc: Vec<[Vec<f64>; 3]> = (0..channels)
                        .map(|_| {
                            if gradient {
                                std::array::from_fn(|_| vec![0.0; count])
                            } else {
                                std::array::from_fn(|_| vec![])
                            }
                        })
                        .collect();
                    let mut tc: Vec<Vec<f64>> = (0..channels)
                        .map(|_| if meta { vec![0.0; count] } else { vec![] })
                        .collect();
                    for (k, ch, c, wf) in &active {
                        let bl = &bufs[*k];
                        let (pr, pi) = bl.value.bands(c);
                        let nb = wf.len();
                        for i in 0..nb {
                            let f = wf[i];
                            for g in 0..count {
                                let vr = pr[(g, i)];
                                let vi = pi[(g, i)];
                                rc[*ch][g] += f * (vr * vr + vi * vi);
                            }
                        }
                        if need_grad {
                            for a in 0..3 {
                                let (dr, di) = bl.gradient[a].bands(c);
                                for i in 0..nb {
                                    let f = wf[i];
                                    for g in 0..count {
                                        let vr = pr[(g, i)];
                                        let vi = pi[(g, i)];
                                        let gr = dr[(g, i)];
                                        let gi = di[(g, i)];
                                        if gradient {
                                            gc[*ch][a][g] += 2.0 * f * (vr * gr + vi * gi);
                                        }
                                        if meta {
                                            tc[*ch][g] += 0.5 * f * (gr * gr + gi * gi);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (rc, gc, tc)
                },
            )
            .collect();

        let mut rho_c: Vec<Vec<f64>> = (0..channels).map(|_| vec![0.0; n]).collect();
        let mut grho_c: Vec<[Vec<f64>; 3]> = (0..channels)
            .map(|_| {
                if gradient {
                    std::array::from_fn(|_| vec![0.0; n])
                } else {
                    std::array::from_fn(|_| vec![])
                }
            })
            .collect();
        let mut tau_c: Vec<Vec<f64>> = (0..channels)
            .map(|_| if meta { vec![0.0; n] } else { vec![] })
            .collect();
        for (ci, (rc, gc, tc)) in chunks.into_iter().enumerate() {
            let first = ci * CHUNK;
            let count = rc[0].len();
            for ch in 0..channels {
                rho_c[ch][first..first + count].copy_from_slice(&rc[ch]);
                if gradient {
                    for a in 0..3 {
                        grho_c[ch][a][first..first + count].copy_from_slice(&gc[ch][a]);
                    }
                }
                if meta {
                    tau_c[ch][first..first + count].copy_from_slice(&tc[ch]);
                }
            }
        }
        (rho_c, grho_c, tau_c)
    }

    /// Solve the periodic `PAW-NAO` Kohn-Sham SCF equations and return `(Output, PawCrystalState)`.
    pub fn solve(&self, options: &Options) -> Result<(Output, PawCrystalState)> {
        let def = mandacaru_models::functional(&self.functional)?;
        let kind = def.semilocal;
        let gradient = kind.gradient();
        let meta = kind.meta();
        let rel_xc = self.core.relativistic_exchange && kind.relativistic_exchange();

        let nk = self.kpoints.len();
        let m = self.basis.orbitals.len();
        let n = self.grid.len();
        let atoms = self.atoms_species.len();

        let polarized = options.moment.is_some()
            || options.free_moment
            || options.starts.iter().any(|&v| v != 0.0);
        let channels = if polarized { 2 } else { 1 };
        let degeneracy = if polarized { 1.0 } else { 2.0 };
        let blocks = channels * nk;
        let k_weights: Vec<f64> = self.kpoints.iter().map(|kp| kp.weight).collect();

        // Build initial Fock matrices from superposed free-atom smooth densities + reference Q_ion.
        let mut init_rho = superposed_initial_density(
            &self.ctx,
            &self.grid,
            &self.datasets,
            &self.atoms_species,
            &vec![1.0; atoms],
        )?;
        let init_ne: f64 = (0..n).map(|g| self.grid.weight[g] * init_rho[g]).sum();
        let q_ion_sum: f64 = self
            .elec
            .channels
            .iter()
            .enumerate()
            .filter(|(_, ch)| ch.l == 0)
            .map(|(c, _)| self.elec.q_ion[c] * (4.0 * std::f64::consts::PI).sqrt())
            .sum();
        let target_smooth = (self.n_electrons - q_ion_sum).max(1e-6);
        if init_ne > 1e-10 {
            let scale = target_smooth / init_ne;
            for v in &mut init_rho {
                *v *= scale;
            }
        }
        let init_mag: Vec<f64> = if polarized {
            let fracs: Vec<f64> = (0..atoms)
                .map(|a| {
                    let z = self.elec.charges[a];
                    let mu = if a < options.starts.len() {
                        options.starts[a]
                    } else if let Some(tot_m) = options.moment {
                        tot_m / atoms as f64
                    } else {
                        0.0
                    };
                    if z > 0.0 && mu != 0.0 {
                        (mu / z).clamp(-0.9, 0.9)
                    } else {
                        0.0
                    }
                })
                .collect();
            superposed_initial_density(
                &self.ctx,
                &self.grid,
                &self.datasets,
                &self.atoms_species,
                &fracs,
            )?
        } else {
            vec![]
        };

        let mut fock_in = self.initial_fock(&init_rho, &init_mag, channels, rel_xc)?;
        let mut rho_in = init_rho;

        let policy_input = mandacaru_models::scf_policy::CrystalScfPolicyInput {
            algorithm: options.algorithm.as_deref(),
            eigensolver: options.eigensolver.as_deref(),
            initial_guess: options.initial_guess.as_deref(),
            preconditioner: options.preconditioner.as_deref(),
            kerker_q0: options.kerker_q0,
            resta_eps0: options.resta_eps0,
            mixing: options.mixing,
            spin_mixing: options.spin_mixing,
            history: options.history,
            level_shift: options.level_shift,
        };
        let policy = mandacaru_models::scf_policy::ResolvedCrystalScfPolicy::resolve(
            &policy_input,
            true,
            false,
            false,
            false,
            polarized,
        )?;
        let compute_device = match self.ctx.device() {
            Some(dev) => format!("GPU ({}, {})", dev.name(), dev.backend()),
            None => self.ctx.device_report(),
        };
        let mesh = options.mesh;
        self.ctx.report(|| {
            let mut p = mandacaru_math::progress::Progress::new("setup")
                .text("section", "BASIS")
                .text("name", "PAW-NAO")
                .count("integration_level", usize::from(self.integration_level))
                .text("radial_grid", self.basis.grid_options.radial_grid.as_str())
                .text(
                    "angular_pruning",
                    self.basis.grid_options.angular_pruning.as_str(),
                )
                .text("partition", self.basis.grid_options.partition.as_str());
            if let Some(rp) = self.basis.grid_options.radial_points {
                p = p.count("radial_points", rp);
            }
            if let Some(d) = self.basis.grid_options.angular_degree {
                p = p.count("angular_degree", d);
            }
            p.count("m_orbitals", m)
                .count("n_points", n)
                .text("precision", "float64")
                .text(
                    "integration_grid",
                    "atom-centered (grid_spacing ignored for integration)",
                )
        });
        self.ctx.report(|| {
            let mut block = mandacaru_math::progress::Progress::new("setup")
                .text("section", "SCF SETUP")
                .text("functional", &options.functional)
                .text("scf_eigensolver", policy.eigensolver.as_str())
                .text("scf_mixer", policy.algorithm.log_label())
                .text("scf_initial_guess", "superposed-density")
                .text("scf_preconditioner", policy.preconditioner.describe());
            if let Some(beta) = policy.reported_mixing {
                block = block.text("scf_mixing", format!("{beta:.3}"));
            }
            if let Some(sbeta) = policy.reported_spin_mixing {
                block = block.text("scf_spin_mixing", format!("{sbeta:.3}"));
            }
            if let Some(shift) = policy.level_shift {
                block = block.text("scf_level_shift_Ha", format!("{shift:.3}"));
            }
            block
                .text("mesh", format!("({}, {}, {})", mesh[0], mesh[1], mesh[2]))
                .count("nk_full", nk)
                .count("nk_ibz", nk)
                .count("symmetry_operations", 1)
                .count("n_points", n)
                .count("m_orbitals", m)
                .text("compute_device", &compute_device)
        });
        let precond_spec = policy.preconditioner;
        let tf_fallback_qmax = policy.kerker_q0_pos.unwrap_or(1.5);
        let block_k_weights: Vec<f64> = (0..blocks).map(|b| k_weights[b % nk]).collect();
        let mut mixer = crate::scf::mixer::FockBlockMixer::<f64>::new(
            policy.algorithm,
            policy.history,
            policy.beta_charge,
            policy.beta_spin,
            block_k_weights,
            m,
            nk,
            channels,
        );
        let mut prev_orthonormal_d: Vec<DMatrix<Complex64>> = vec![];
        let mut prev_orth_vecs: Vec<Option<DMatrix<Complex64>>> = vec![None; blocks];
        let n_occ_max = (self.n_electrons / degeneracy).ceil() as usize;
        let iter_nbands = {
            let extra = if options.smearing > 0.0 {
                (n_occ_max / 4).clamp(6, 24)
            } else {
                4
            };
            (n_occ_max + extra).clamp(1, m)
        };
        let function_atom: Vec<usize> = self.basis.orbitals.iter().map(|o| o.atom).collect();

        let mut prev_energy: Option<f64> = None;
        let mut scf_rows = Vec::new();
        let mut converged = false;

        let mut last_state: Option<PawCrystalState> = None;
        let mut last_energies = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0); // tot, kin, en, h, xc, ts, fermi
        let mut last_grid_ne = 0.0;
        let mut last_magmom = 0.0;
        let mut iterations = 0usize;

        for iter in 0..options.max_iterations.max(1) {
            self.ctx.check_cancelled()?;
            iterations = iter + 1;

            // 1. Diagonalize generalized eigenproblem at every (ch, k) via shared BLAS eigensolver.
            let tol_lo = (options.tolerance * 0.1).clamp(1e-12, 1e-4);
            let iter_tol = mixer
                .prev_res_norm
                .map_or(1e-4, |r| (r * 0.05).clamp(tol_lo, 1e-4));
            let mut coefficients = Vec::with_capacity(blocks);
            let mut eigenvalues = Vec::with_capacity(blocks);
            for b in 0..blocks {
                let k = b % nk;
                let x = &self.lowdin[k];
                let f_orth = crate::scf::linalg::cx_congruence_hermitian(x, &fock_in[b]);
                let (vals, vecs, sub) = crate::scf::eigen::solve_orthonormal_block(
                    &self.ctx,
                    &f_orth,
                    policy.eigensolver,
                    policy.level_shift,
                    prev_orthonormal_d.get(b),
                    prev_orth_vecs[b].as_ref(),
                    iter_nbands,
                    n_occ_max,
                    iter_tol,
                    iter,
                    mixer.prev_res_norm,
                )?;
                if sub.is_some() {
                    prev_orth_vecs[b] = sub;
                }
                let c = crate::scf::linalg::cx_mul(x, &vecs);
                coefficients.push(c);
                eigenvalues.push(vals);
            }

            // 2. Occupations, Fermi level, entropy term.
            let (occupations, fermi_level, entropy_term) = compute_occupations(
                &eigenvalues,
                &k_weights,
                nk,
                channels,
                degeneracy,
                self.n_electrons,
                options,
            )?;

            // 3. Evaluate smooth density, gradients, tau on PeriodicGrid.
            let (rho_c, grho_c, tau_c) =
                self.evaluate_smooth_density(&coefficients, &occupations, channels, gradient, meta);
            let rho: Vec<f64> = if channels == 1 {
                rho_c[0].clone()
            } else {
                (0..n).map(|g| rho_c[0][g] + rho_c[1][g]).collect()
            };
            let grid_electrons: f64 = (0..n).map(|g| self.grid.weight[g] * rho[g]).sum();

            // 4. Projected density matrices `D^a_s` (`p_a x p_a` real symmetric) & compensation moments `Q`.
            let mut d_proj: Vec<Vec<DMatrix<f64>>> = (0..atoms)
                .map(|a| {
                    let np = self.terms[self.atoms_species[a]].projectors.len();
                    (0..channels).map(|_| DMatrix::zeros(np, np)).collect()
                })
                .collect();
            let mut e_kin = 0.0_f64;
            let mut e_sr = 0.0_f64;
            let mut n_up = 0.0_f64;
            let mut n_dn = 0.0_f64;
            for ch in 0..channels {
                for k in 0..nk {
                    let b = ch * nk + k;
                    let wk = self.kpoints[k].weight;
                    let mut m_k = DMatrix::<Complex64>::zeros(m, m);
                    for i in 0..m {
                        let f = occupations[b][i];
                        if f.abs() > 1e-14 {
                            let col = coefficients[b].column(i);
                            m_k += (col * col.adjoint()) * Complex64::new(f, 0.0);
                            if ch == 0 {
                                n_up += wk * f;
                            } else {
                                n_dn += wk * f;
                            }
                        }
                    }
                    // E_kin and E_sr: Tr(M_k * Op) = sum_{ij} M_k[j, i] Op[i, j]
                    let mut tk_sum = 0.0;
                    let mut sr_sum = 0.0;
                    for i in 0..m {
                        for j in 0..m {
                            let mij = m_k[(j, i)];
                            tk_sum += (mij * self.kinetic[k][(i, j)]).re;
                            sr_sum += (mij * self.v_sr_k[k][(i, j)]).re;
                        }
                    }
                    e_kin += wk * tk_sum;
                    e_sr += wk * sr_sum;

                    for a in 0..atoms {
                        let p_mat = &self.projections[k][a];
                        if p_mat.ncols() == 0 {
                            continue;
                        }
                        let pm = p_mat.adjoint() * &m_k * p_mat;
                        let dst = &mut d_proj[a][ch];
                        let np = dst.nrows();
                        for i in 0..np {
                            for j in 0..np {
                                dst[(i, j)] += wk * pm[(i, j)].re;
                            }
                        }
                    }
                }
            }
            for a in 0..atoms {
                for ch in 0..channels {
                    let dst = &mut d_proj[a][ch];
                    let np = dst.nrows();
                    for i in 0..np {
                        for j in (i + 1)..np {
                            let avg = 0.5 * (dst[(i, j)] + dst[(j, i)]);
                            dst[(i, j)] = avg;
                            dst[(j, i)] = avg;
                        }
                    }
                }
            }
            let d_tot: Vec<DMatrix<f64>> = (0..atoms)
                .map(|a| {
                    if channels == 1 {
                        d_proj[a][0].clone()
                    } else {
                        &d_proj[a][0] + &d_proj[a][1]
                    }
                })
                .collect();

            // Compensation moments Q_c = Tr(D^a B^a_L) (valence augmentation only; core is neutral).
            let n_ch = self.elec.channels.len();
            let mut q_moments = vec![0.0_f64; n_ch];
            for (a, &s) in self.atoms_species.iter().enumerate() {
                let (start, _) = self.elec.atom_channels[a];
                for (local_idx, mp) in self.terms[s].multipoles.iter().enumerate() {
                    let tr: f64 = d_tot[a]
                        .iter()
                        .zip(mp.block.iter())
                        .map(|(d, b_el)| d * b_el)
                        .sum();
                    q_moments[start + local_idx] += tr;
                }
            }

            // 5. Smooth Hartree + periodic compensation potential + exact smooth-comp adjoint.
            let v_map = self.es.hartree(&self.grid, &rho)?;
            let v_adj = self.es.hartree_adjoint(&self.grid, &rho)?;
            let v_h: Vec<f64> = v_map
                .iter()
                .zip(&v_adj)
                .map(|(a, b)| 0.5 * (a + b))
                .collect();
            let e_h: f64 = 0.5
                * (0..n)
                    .map(|g| self.grid.weight[g] * rho[g] * v_h[g])
                    .sum::<f64>();
            let e_lr: f64 = (0..n)
                .map(|g| self.grid.weight[g] * rho[g] * self.elec.v_lr_grid[g])
                .sum();
            let v_comp = self
                .elec
                .compensation_potential(&self.grid, &self.es, &q_moments);
            let w_smooth = self
                .elec
                .smooth_compensation_moments(&self.grid, &self.es, &rho);
            let e_smooth_comp: f64 = q_moments.iter().zip(&w_smooth).map(|(q, w)| q * w).sum();

            // Dense compensation + ion terms.
            let q_vec = DVector::from_column_slice(&q_moments);
            let uq = &self.elec.u * &q_vec;
            let e_comp_comp = 0.5 * q_vec.dot(&uq);
            let e_comp_ion: f64 = q_moments
                .iter()
                .zip(&self.elec.u_ion)
                .map(|(q, ui)| q * ui)
                .sum();
            let e_linear: f64 = q_moments
                .iter()
                .zip(&self.elec.linear)
                .map(|(q, l)| q * l)
                .sum();

            // 6. Smooth XC with NLCC + smooth core tau.
            let mut rho_s: Vec<Vec<f64>> = if channels == 1 {
                vec![rho_c[0].iter().map(|&r| 0.5 * r).collect()]
            } else {
                rho_c.clone()
            };
            let mut grho_s: Vec<[Vec<f64>; 3]> = if !gradient {
                vec![]
            } else if channels == 1 {
                vec![std::array::from_fn(|a| {
                    grho_c[0][a].iter().map(|&v| 0.5 * v).collect()
                })]
            } else {
                grho_c.clone()
            };
            let mut tau_s: Vec<Vec<f64>> = if !meta {
                vec![]
            } else if channels == 1 {
                vec![tau_c[0].iter().map(|&t| 0.5 * t).collect()]
            } else {
                tau_c.clone()
            };
            if self.core.has_density {
                for ch in 0..channels {
                    for g in 0..n {
                        rho_s[ch][g] += 0.5 * self.core.rho[g];
                    }
                    if gradient {
                        for a in 0..3 {
                            for g in 0..n {
                                grho_s[ch][a][g] += 0.5 * self.core.grho[a][g];
                            }
                        }
                    }
                }
            }
            if self.core.has_tau && meta {
                for ch in 0..channels {
                    for g in 0..n {
                        tau_s[ch][g] += 0.5 * self.core.tau[g];
                    }
                }
            }
            let (e_xc_smooth, scalar, vector, tau_slope, energy_density) = xc_fields_with(
                &self.functional,
                &self.grid.weight,
                &rho_s,
                &grho_s,
                &tau_s,
                rel_xc,
            )?;

            // 7. One-center PAW terms: D_ion + exact sphere Hartree + exact sphere XC + moment mu.
            let mu_comp: Vec<f64> = (0..n_ch)
                .map(|c| w_smooth[c] + uq[c] + self.elec.u_ion[c] + self.elec.linear[c])
                .collect();

            let mut e_1c_lin = 0.0_f64;
            let mut e_sphere_h = 0.0_f64;
            let mut e_sphere_xc = 0.0_f64;
            let mut proj_ops: Vec<Vec<DMatrix<f64>>> = Vec::with_capacity(atoms);

            for (a, &s) in self.atoms_species.iter().enumerate() {
                let t = &self.terms[s];
                let np = t.projectors.len();
                let ks_coupling = &t.coupling + &t.ks_difference;
                e_1c_lin += d_tot[a]
                    .iter()
                    .zip(ks_coupling.iter())
                    .map(|(d, c)| d * c)
                    .sum::<f64>();

                let mut base_op = ks_coupling;
                let (start, _) = self.elec.atom_channels[a];
                for (local_idx, mp) in t.multipoles.iter().enumerate() {
                    base_op += &mp.block * mu_comp[start + local_idx];
                }

                // Exact one-center Hartree remainder: 1/2 sum_k w_k (Tr[F_k (D - D0)])^2
                if self.exact_hartree[s] && np > 0 {
                    let dd = &d_tot[a] - &self.reference_d[s];
                    for (fk, &wk) in t.factors.iter().zip(&t.weights) {
                        let proj: f64 = fk.iter().zip(dd.iter()).map(|(f, x)| f * x).sum();
                        e_sphere_h += 0.5 * wk * proj * proj;
                        base_op += fk * (wk * proj);
                    }
                }

                let mut ops_a: Vec<DMatrix<f64>> = (0..channels).map(|_| base_op.clone()).collect();
                // Exact one-center XC remainder (lattice-invariant angular rule).
                if let Some(xc_sp) = &self.xc_spheres[s] {
                    let (ex_a, xc_ops) = xc_sp.evaluate(&self.ctx, &d_proj[a])?;
                    e_sphere_xc += ex_a;
                    for ch in 0..channels {
                        ops_a[ch] += &xc_ops[ch];
                    }
                }
                proj_ops.push(ops_a);
            }

            let e_elec_total = e_h
                + e_lr
                + e_smooth_comp
                + e_comp_comp
                + e_comp_ion
                + e_linear
                + self.elec.e_ion
                + self.elec.ion_constant;
            let total_energy = e_kin
                + e_sr
                + e_elec_total
                + e_xc_smooth
                + e_1c_lin
                + e_sphere_h
                + e_sphere_xc
                + self.elec.species_constant
                + entropy_term;

            // 8. Build output Fock matrices F_out[b] and (fused in one grid pass) charge-channel
            //    preconditioner shift `damp_mat` on the exact density residual `rho - rho_in`.
            let damp_v: Option<Vec<f64>> = self.es.damping_potential(
                &self.grid,
                precond_spec,
                &rho,
                &rho_in,
                None,
                None,
                tf_fallback_qmax,
            );
            let v_grid_eff: Vec<Vec<f64>> = (0..channels)
                .map(|ch| {
                    (0..n)
                        .map(|g| self.elec.v_lr_grid[g] + v_h[g] + v_comp[g] + scalar[ch][g])
                        .collect()
                })
                .collect();
            let (mut fock_out, damp_mat) = self.project_grid_potential(
                &v_grid_eff,
                &vector,
                &tau_slope,
                damp_v.as_deref(),
                channels,
                gradient,
                meta,
            );
            for ch in 0..channels {
                for k in 0..nk {
                    let b = ch * nk + k;
                    fock_out[b] += &self.kinetic[k] + &self.v_sr_k[k];
                    for a in 0..atoms {
                        let p_mat = &self.projections[k][a];
                        if p_mat.ncols() == 0 {
                            continue;
                        }
                        let op_c = proj_ops[a][ch].map(|x| Complex64::new(x, 0.0));
                        fock_out[b] += p_mat * op_c * p_mat.adjoint();
                    }
                    fock_out[b] = hermitian(&fock_out[b]);
                }
            }

            // 9. Residual & convergence check (commutator/Fock residual).
            if policy.level_shift.is_some() {
                prev_orthonormal_d.clear();
            }
            let mut res_sq = 0.0_f64;
            let mut res_count = 0usize;
            let mut err_vec = Vec::with_capacity(blocks * 2 * m * m);
            for b in 0..blocks {
                if policy.level_shift.is_some() {
                    let k = b % nk;
                    let d_b =
                        crate::scf::linalg::cx_density_matrix(&coefficients[b], &occupations[b]);
                    let sd =
                        crate::scf::linalg::cx_congruence_hermitian(&self.paw_overlap[k], &d_b);
                    let d_orth = crate::scf::linalg::cx_congruence_hermitian(&self.lowdin[k], &sd)
                        .map(|z| z * Complex64::new(1.0 / degeneracy, 0.0));
                    prev_orthonormal_d.push(d_orth);
                }
                let d = &fock_out[b] - &fock_in[b];
                for z in d.iter() {
                    res_sq += z.norm_sqr();
                }
                res_count += d.len();
                err_vec.extend(crate::scf::mixer::flatten_cx(&d));
            }
            let residual = (res_sq / res_count.max(1) as f64).sqrt();
            let delta = prev_energy.map(|e| total_energy - e);
            let magmom = if polarized { n_up - n_dn } else { 0.0 };

            scf_rows.push(ScfRow {
                iteration: iterations,
                energy: total_energy,
                delta,
                residual,
                moment: polarized.then_some(magmom),
            });
            self.ctx.report(|| {
                let row = mandacaru_math::progress::Progress::new("crystal_scf")
                    .count("iteration", iterations)
                    .energy("energy", total_energy)
                    .energy_if("delta", delta)
                    .number("residual", residual);
                if polarized {
                    row.number("moment", magmom)
                } else {
                    row
                }
            });

            let energy_ok = delta.is_some_and(|d| d.abs() < options.tolerance);
            let fock_ok = residual < (options.tolerance * 1e4).clamp(1e-9, 1e-4);
            last_grid_ne = grid_electrons;
            last_magmom = magmom;
            last_energies = (
                total_energy,
                e_kin,
                e_sr + e_lr,
                e_h + e_smooth_comp + e_comp_comp + e_sphere_h,
                e_xc_smooth + e_sphere_xc,
                entropy_term,
                fermi_level,
            );
            last_state = Some(PawCrystalState {
                channels,
                coefficients,
                occupations,
                eigenvalues,
                rho: rho.clone(),
                hartree: v_h,
                comp_potential: v_comp,
                scalar,
                vector,
                tau_slope,
                energy_density,
                q_moments,
                projector_operators: proj_ops,
            });

            if energy_ok && fock_ok {
                converged = true;
                break;
            }
            prev_energy = Some(total_energy);

            // 10. Shared preconditioned Pulay/DIIS, linear, or adaptive-damped Fock + `rho_in` update.
            mixer.observe_residual(residual);
            let mut target_next = fock_out;
            if let Some(ref dm) = damp_mat {
                for b in 0..blocks {
                    target_next[b] -= &dm[b % nk];
                }
            }
            let both_channels_active = polarized && n_up > 1e-10 && n_dn > 1e-10;
            let (next_fock, next_rho) = mixer.update(
                &fock_in,
                target_next,
                err_vec,
                both_channels_active,
                true,
                iter >= 1,
                Some(&rho_in),
                Some(&rho),
            );
            fock_in = next_fock;
            if let Some(nr) = next_rho {
                rho_in = nr;
            }
        }

        let state = last_state.ok_or_else(|| invalid("SCF ran zero iterations"))?;
        let (mulliken_charges, mulliken_spin) = crate::scf::diagnostics::mulliken_from_orbitals(
            &self.paw_overlap,
            &state.coefficients,
            &state.occupations,
            &k_weights,
            channels,
            &function_atom,
            &self.elec.charges,
        );
        // Shift reported band energies and Fermi level by the 3D Gaussian-ion reference
        // `2 pi sigma^2 sum(Z) / V` so eigenvalues match PAW-LCAO conventions (keeping
        // `state.eigenvalues` unshifted for analytic derivatives).
        let reference = if !self.grid.cell.is_isolated() {
            let total_z: f64 = self.elec.charges.iter().sum();
            2.0 * std::f64::consts::PI
                * electrostatics::PAW_SIGMA
                * electrostatics::PAW_SIGMA
                * total_z
                / self.grid.cell.volume
        } else {
            0.0
        };
        let reported_eigenvalues: Vec<Vec<f64>> = state
            .eigenvalues
            .iter()
            .map(|row| row.iter().map(|&e| e + reference).collect())
            .collect();
        let kpoints_out: Vec<([f64; 3], f64)> = self
            .kpoints
            .iter()
            .map(|kp| (kp.fraction, kp.weight))
            .collect();
        let output = Output {
            energy: last_energies.0,
            kinetic: last_energies.1,
            electron_nuclear: last_energies.2,
            hartree: last_energies.3,
            exchange_correlation: last_energies.4,
            nuclear_repulsion: self.elec.e_ion + self.elec.ion_constant,
            entropy_term: last_energies.5,
            second_order: 0.0,
            exact_exchange: 0.0,
            hubbard_energy: 0.0,
            hubbard: vec![],
            grid_electrons: last_grid_ne,
            atomic_charges: vec![],
            mulliken_charges,
            mulliken_spin,
            magnetic_moment: last_magmom,
            fermi: last_energies.6 + reference,
            iterations,
            symmetry_operations: 1,
            spin_flip_operations: 0,
            antiunitary_operations: 0,
            spin_orbit: 0.0,
            multigrid: None,
            eigensolve: Default::default(),
            fock: StateBlocks::Empty,
            converged,
            eigenvalues: reported_eigenvalues,
            kpoints: kpoints_out.clone(),
            irreducible_kpoints: kpoints_out,
            scaled_zora: None,
            grid_points: n,
            exchange_points: 0,
            collinear_sweep_points: 0,
            orbitals: m,
            bloch_memory_mib: 0.0,
            scf_iterations: scf_rows,
            solvation: None,
        };
        Ok((output, state))
    }

    /// Initial Fock matrices from the superposed smooth atomic density & reference compensation moments.
    fn initial_fock(
        &self,
        rho: &[f64],
        mag: &[f64],
        channels: usize,
        rel_xc: bool,
    ) -> Result<Vec<DMatrix<Complex64>>> {
        let n = self.grid.len();
        let nk = self.kpoints.len();
        let q = &self.elec.q_ion;

        let v_map = self.es.hartree(&self.grid, rho)?;
        let v_adj = self.es.hartree_adjoint(&self.grid, rho)?;
        let v_h: Vec<f64> = v_map
            .iter()
            .zip(&v_adj)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let v_comp = self.elec.compensation_potential(&self.grid, &self.es, q);
        let w_smooth = self
            .elec
            .smooth_compensation_moments(&self.grid, &self.es, rho);
        let q_vec = DVector::from_column_slice(q);
        let uq = &self.elec.u * &q_vec;
        let mu_comp: Vec<f64> = (0..q.len())
            .map(|c| w_smooth[c] + uq[c] + self.elec.u_ion[c] + self.elec.linear[c])
            .collect();

        // Use LDA XC for the initial guess so we don't need gradients/tau of the superposed density.
        let mut rho_s: Vec<Vec<f64>> = if channels == 1 {
            vec![rho.iter().map(|&r| 0.5 * r).collect()]
        } else {
            let up: Vec<f64> = (0..n).map(|g| (0.5 * (rho[g] + mag[g])).max(0.0)).collect();
            let dn: Vec<f64> = (0..n).map(|g| (0.5 * (rho[g] - mag[g])).max(0.0)).collect();
            vec![up, dn]
        };
        if self.core.has_density {
            for ch in 0..channels {
                for g in 0..n {
                    rho_s[ch][g] += 0.5 * self.core.rho[g];
                }
            }
        }
        let (_, scalar, _, _, _) =
            xc_fields_with("lda", &self.grid.weight, &rho_s, &[], &[], rel_xc)?;
        let v_grid: Vec<Vec<f64>> = (0..channels)
            .map(|ch| {
                (0..n)
                    .map(|g| self.elec.v_lr_grid[g] + v_h[g] + v_comp[g] + scalar[ch][g])
                    .collect()
            })
            .collect();
        let (mut fock, _) =
            self.project_grid_potential(&v_grid, &[], &[], None, channels, false, false);
        for (a, &s) in self.atoms_species.iter().enumerate() {
            let t = &self.terms[s];
            let mut op = &t.coupling + &t.ks_difference;
            let (start, _) = self.elec.atom_channels[a];
            for (local_idx, mp) in t.multipoles.iter().enumerate() {
                op += &mp.block * mu_comp[start + local_idx];
            }
            let op_c = op.map(|x| Complex64::new(x, 0.0));
            for ch in 0..channels {
                for k in 0..nk {
                    let b = ch * nk + k;
                    let p_mat = &self.projections[k][a];
                    if p_mat.ncols() > 0 {
                        fock[b] += p_mat * &op_c * p_mat.adjoint();
                    }
                }
            }
        }
        for ch in 0..channels {
            for k in 0..nk {
                let b = ch * nk + k;
                fock[b] += &self.kinetic[k] + &self.v_sr_k[k];
                fock[b] = hermitian(&fock[b]);
            }
        }
        Ok(fock)
    }

    /// Analytic forces (Hartree/Bohr, `-dE/dR`) and optional stress `(1/V) dE/d eps` (Hartree/Bohr^3,
    /// tensile positive) of the converged `state`.
    pub fn derivatives(
        &self,
        state: &PawCrystalState,
        stress: bool,
    ) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
        gradient::derivatives(self, state, stress)
    }
}

/// Compute band occupations, Fermi level, and electronic entropy term (`-T S`).
#[allow(clippy::too_many_arguments)]
fn compute_occupations(
    eigenvalues: &[Vec<f64>],
    k_weights: &[f64],
    nk: usize,
    channels: usize,
    degeneracy: f64,
    n_electrons: f64,
    options: &Options,
) -> Result<(Vec<Vec<f64>>, f64, f64)> {
    let blocks = channels * nk;
    if options.smearing > 0.0 {
        let eval_channel = |slice: &[Vec<f64>],
                            weights: &[f64],
                            target: f64,
                            deg: f64|
         -> Result<(Vec<Vec<f64>>, f64, f64)> {
            let ef = fermi_gapped(
                slice,
                weights,
                target,
                options.scheme,
                options.smearing,
                deg,
            )?;
            let mut occs = Vec::with_capacity(slice.len());
            let mut ent = 0.0;
            for (k, levels) in slice.iter().enumerate() {
                let wk = weights[k];
                let mut f_k = Vec::with_capacity(levels.len());
                for &e in levels {
                    let x = (e - ef) / options.smearing;
                    f_k.push(deg * options.scheme.occupation(x));
                    ent -= options.smearing * deg * wk * options.scheme.entropy(x);
                }
                occs.push(f_k);
            }
            Ok((occs, ef, ent))
        };
        if channels == 2 && !options.free_moment {
            if let Some(mom) = options.moment {
                let targets = [0.5 * (n_electrons + mom), 0.5 * (n_electrons - mom)];
                let mut occs = Vec::with_capacity(blocks);
                let mut fermi_avg = 0.0;
                let mut ent_tot = 0.0;
                for (ch, &target) in targets.iter().enumerate() {
                    let slice = &eigenvalues[ch * nk..(ch + 1) * nk];
                    let (f_ch, ef, ent) = eval_channel(slice, k_weights, target, 1.0)?;
                    occs.extend(f_ch);
                    fermi_avg += 0.5 * ef;
                    ent_tot += ent;
                }
                return Ok((occs, fermi_avg, ent_tot));
            }
        }
        let all_weights: Vec<f64> = (0..channels)
            .flat_map(|_| k_weights.iter().copied())
            .collect();
        return eval_channel(eigenvalues, &all_weights, n_electrons, degeneracy);
    }

    // Zero smearing: aufbau filling.
    let fill_channel =
        |slice: &[Vec<f64>], target_bands: f64, deg: f64| -> Result<(Vec<Vec<f64>>, f64)> {
            let mut order: Vec<(usize, usize)> = (0..slice.len())
                .flat_map(|k| (0..slice[k].len()).map(move |i| (k, i)))
                .collect();
            order.sort_by(|&(k1, i1), &(k2, i2)| {
                slice[k1][i1]
                    .partial_cmp(&slice[k2][i2])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut out: Vec<Vec<f64>> = slice.iter().map(|v| vec![0.0; v.len()]).collect();
            let mut left = target_bands;
            let mut top = f64::NEG_INFINITY;
            for (k, i) in order {
                let w = k_weights[k];
                if left <= 1e-9 * w {
                    break;
                }
                let frac = if left >= (1.0 - 1e-9) * w {
                    1.0
                } else {
                    left / w
                };
                out[k][i] = deg * frac;
                left -= w * frac;
                top = slice[k][i];
            }
            Ok((out, top))
        };

    if channels == 1 {
        let (occs, ef) = fill_channel(eigenvalues, n_electrons / degeneracy, degeneracy)?;
        Ok((occs, ef, 0.0))
    } else if let Some(mom) = options.moment {
        let n_up = 0.5 * (n_electrons + mom);
        let n_dn = 0.5 * (n_electrons - mom);
        let (mut o_up, ef_u) = fill_channel(&eigenvalues[..nk], n_up, 1.0)?;
        let (o_dn, ef_d) = fill_channel(&eigenvalues[nk..], n_dn, 1.0)?;
        o_up.extend(o_dn);
        Ok((o_up, ef_u.max(ef_d), 0.0))
    } else {
        // Free moment at zero smearing: sort across both spin channels jointly.
        let mut order: Vec<(usize, usize)> = (0..blocks)
            .flat_map(|b| (0..eigenvalues[b].len()).map(move |i| (b, i)))
            .collect();
        order.sort_by(|&(b1, i1), &(b2, i2)| {
            eigenvalues[b1][i1]
                .partial_cmp(&eigenvalues[b2][i2])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut out: Vec<Vec<f64>> = eigenvalues.iter().map(|v| vec![0.0; v.len()]).collect();
        let mut left = n_electrons;
        let mut top = f64::NEG_INFINITY;
        for (b, i) in order {
            let w = k_weights[b % nk];
            if left <= 1e-9 * w {
                break;
            }
            let frac = if left >= (1.0 - 1e-9) * w {
                1.0
            } else {
                left / w
            };
            out[b][i] = frac;
            left -= w * frac;
            top = eigenvalues[b][i];
        }
        Ok((out, top, 0.0))
    }
}
