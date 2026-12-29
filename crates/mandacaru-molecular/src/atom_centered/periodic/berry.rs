//! Modern theory of polarization (King–Smith–Vanderbilt Berry phase) and Born effective charge
//! tensors $Z^*_{\kappa,\alpha\beta}$ for periodic `NAO-AE` crystals.
//!
//! Conventions (atomic units):
//! - Bloch sums in [`super::bloch`] use the periodic gauge
//!   $\chi_a^{\mathbf{k}}(\mathbf{r}) = \sum_{\mathbf{T}} e^{i \mathbf{k}\cdot\mathbf{T}}
//!   \phi_a(\mathbf{r} - \mathbf{R}_a - \mathbf{T})$, which satisfies
//!   $\chi_a^{\mathbf{k}+\mathbf{b}_j}(\mathbf{r}) = \chi_a^{\mathbf{k}}(\mathbf{r})$.
//! - Neighboring periodic-part overlap matrix along reciprocal vector $\Delta\mathbf{k} = \mathbf{b}_j / N_j$:
//!   $$M_{mn}(\mathbf{k}_s, \mathbf{k}_{s+1}) = (C^{\mathbf{k}_s})^\dagger
//!   \left[\sum_g w_g e^{-i \Delta\mathbf{k}\cdot\mathbf{r}_g}
//!   \chi^{\mathbf{k}_s *}(\mathbf{r}_g) \chi^{\mathbf{k}_{s+1}}(\mathbf{r}_g)\right]
//!   C^{\mathbf{k}_{s+1}},$$
//!   which is strictly lattice-periodic under $\mathbf{r}_g \to \mathbf{r}_g + \mathbf{T}$ for every
//!   link including the zone-boundary wrap $\mathbf{k}_{N_j-1} \to \mathbf{k}_0 + \mathbf{b}_j$.
//! - String Berry phases, circular averages, and ionic + electronic assembly reuse the model-free
//!   algebra in [`mandacaru_periodic::berry::links`] and
//!   [`mandacaru_periodic::berry::polarization`].
//! - Born effective charges $Z^*_{\kappa,\alpha\beta} = \Omega \, \partial P_\alpha / \partial u_{\kappa\beta}$
//!   are evaluated by central finite differences with branch-aware folding of polarization quanta,
//!   optional space-group orbit reduction via [`mandacaru_periodic::space_group::detect`], and
//!   Acoustic Sum Rule (ASR) diagnostics/enforcement.

use super::bloch::{Bloch, Cx, CHUNK};
use super::driver::{solve_kept, Held, Problem};
use super::lattice::{Cell, KPoint};
use super::solid::{Solid, State};
use crate::atom_centered::grid::Level;
use crate::born_charges::{acoustic_sum_rule, impose_asr, AcousticSumRule};
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{Context, Result};
use mandacaru_periodic::berry::{
    link_tolerance, links,
    perturbation::{MAGNETIZATION_TOLERANCE, MAX_DISPLACEMENT, QUARTER},
    polarization::{assemble, spread_warnings, Polarization},
    OCCUPATION_TOLERANCE,
};
use mandacaru_periodic::space_group::{self, Magnetism, Structure, Tolerances};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex;
use rayon::prelude::*;

type Matrix<R> = DMatrix<Complex<R>>;

/// Request parameters for periodic `NAO-AE` Born effective charges.
#[derive(Clone, Debug)]
pub struct PeriodicBornRequest {
    /// String mesh `(n1, n2, n3)` for Berry-phase polarization (if `None`, uses `problem.options.mesh`,
    /// requiring each axis `>= 2`).
    pub berry_mesh: Option<[usize; 3]>,
    /// Atomic Cartesian displacement step in Bohr (default `0.01`).
    pub displacement: f64,
    /// Use space-group symmetry (`space_group::detect`) to compute only irreducible atomic
    /// displacements and expand $Z^*$ to all symmetry-equivalent atoms.
    pub symmetry_reduce: bool,
    /// Return ASR-symmetrized tensors in `corrected`.
    pub impose_asr: bool,
}

impl Default for PeriodicBornRequest {
    fn default() -> Self {
        Self {
            berry_mesh: None,
            displacement: 0.01,
            symmetry_reduce: true,
            impose_asr: false,
        }
    }
}

/// Result of a periodic `NAO-AE` Born effective charge calculation.
#[derive(Clone, Debug)]
pub struct PeriodicBornResult {
    /// Raw Born effective charge tensors `charges[atom][field_axis][disp_axis]` (units of $e$).
    pub charges: Vec<[[f64; 3]; 3]>,
    /// ASR-corrected tensors when `impose_asr` is requested.
    pub corrected: Option<Vec<[[f64; 3]; 3]>>,
    /// Acoustic sum rule diagnostic on `charges`.
    pub sum_rule: AcousticSumRule,
    /// Displacement step used (Bohr).
    pub displacement: f64,
    /// Berry-phase string mesh used.
    pub berry_mesh: [usize; 3],
    /// Equilibrium cell volume ($\text{Bohr}^3$).
    pub volume: f64,
    /// Equilibrium Berry-phase polarization vector (e/Bohr^2).
    pub polarization: [f64; 3],
    /// Number of perturbed SCF solves performed.
    pub perturbed_runs: usize,
}

fn regular_mesh_points(size: [usize; 3]) -> Vec<KPoint> {
    let total = (size[0] * size[1] * size[2]) as f64;
    let mut out = Vec::with_capacity(size[0] * size[1] * size[2]);
    for i0 in 0..size[0] {
        for i1 in 0..size[1] {
            for i2 in 0..size[2] {
                out.push(KPoint {
                    fraction: [
                        i0 as f64 / size[0] as f64,
                        i1 as f64 / size[1] as f64,
                        i2 as f64 / size[2] as f64,
                    ],
                    weight: 1.0 / total,
                });
            }
        }
    }
    out
}

#[inline]
fn mesh_idx(size: [usize; 3], i: [usize; 3]) -> usize {
    (i[0] * size[1] + i[1]) * size[2] + i[2]
}

fn solid_matches_regular_mesh<R: MolecularReal>(solid: &Solid<R>, size: [usize; 3]) -> bool {
    let total = size[0] * size[1] * size[2];
    if solid.kpoints.len() != total {
        return false;
    }
    let expected = regular_mesh_points(size);
    solid
        .kpoints
        .iter()
        .zip(&expected)
        .all(|(a, b)| (0..3).all(|d| (a.fraction[d] - b.fraction[d]).abs() < 1e-12))
}

fn occupied_counts<R: MolecularReal>(state: &State<R>) -> Result<Vec<usize>> {
    let nk = state.occupations.len() / state.channels.max(1);
    let mut counts = Vec::with_capacity(state.channels);
    for ch in 0..state.channels {
        let mut expected: Option<usize> = None;
        for k in 0..nk {
            let occs = &state.occupations[ch * nk + k];
            let mut n_occ = 0usize;
            for &f in occs {
                let v = f.report();
                if v > 1.0 - OCCUPATION_TOLERANCE {
                    n_occ += 1;
                } else if v > OCCUPATION_TOLERANCE {
                    return Err(invalid(format!(
                        "partial occupation {v:.4} at k-point {k} channel {ch}: Berry-phase \
                         polarization requires an insulating crystal"
                    )));
                }
            }
            match expected {
                None => expected = Some(n_occ),
                Some(prev) if prev != n_occ => {
                    return Err(invalid(
                        "occupied band count varies across the Brillouin zone: crystal is metallic",
                    ));
                }
                _ => {}
            }
        }
        counts.push(expected.unwrap_or(0));
    }
    Ok(counts)
}

/// Compute the AO phase-shifted overlap matrices
/// `S(k1, k2; dk) = sum_g w_g exp(-i dk . r_g) conj(chi^{k1}(r_g)) chi^{k2}(r_g)^T`
/// for all pairs `(k1, k2)` sharing the same wave-vector shift `dk` (Cartesian, Bohr^-1),
/// streaming through `grid.points` once in chunks.
fn overlap_links_for_direction<R: MolecularReal>(
    solid: &Solid<R>,
    pairs: &[(usize, usize)],
    dk_cart: [f64; 3],
) -> Vec<Matrix<R>> {
    let n = solid.grid.len();
    let m = solid.bloch.m();
    let nk = solid.kpoints.len();
    let npairs = pairs.len();

    let w_cos: Vec<R> = (0..n)
        .map(|g| {
            let r = solid.grid.points[g];
            let phase = dk_cart[0] * r[0] + dk_cart[1] * r[1] + dk_cart[2] * r[2];
            solid.weight[g] * R::constant(phase.cos())
        })
        .collect();
    let w_sin: Vec<R> = (0..n)
        .map(|g| {
            let r = solid.grid.points[g];
            let phase = dk_cart[0] * r[0] + dk_cart[1] * r[1] + dk_cart[2] * r[2];
            solid.weight[g] * R::constant(-phase.sin())
        })
        .collect();

    let n_chunks = n.div_ceil(CHUNK);
    let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
    let mut totals: Vec<Matrix<R>> = (0..npairs).map(|_| Matrix::<R>::zeros(m, m)).collect();

    for base in (0..n_chunks).step_by(batch) {
        let stop = (base + batch).min(n_chunks);
        let partials: Vec<Vec<Matrix<R>>> = (base..stop)
            .into_par_iter()
            .map(|ci| {
                let first = ci * CHUNK;
                let end = (first + CHUNK).min(n);
                let pts: Vec<usize> = (first..end).collect();
                let real = solid.bloch.eval_real(&solid.grid, &pts, false);
                let mut bloch_k: Vec<Bloch<R>> = (0..nk)
                    .map(|k| {
                        let mut b = Bloch::zeros([0.; 3], 0, 0, false, false);
                        solid.bloch.project_k(&real, k, &mut b);
                        b
                    })
                    .collect();
                let wc = &w_cos[first..end];
                let ws = &w_sin[first..end];
                let i_unit = Complex::new(R::ZERO, R::ONE);
                let res = pairs
                    .iter()
                    .map(|&(k1, k2)| {
                        let c_part = Cx::cross(&bloch_k[k1].value, &bloch_k[k2].value, wc);
                        let s_part = Cx::cross(&bloch_k[k1].value, &bloch_k[k2].value, ws);
                        c_part + s_part * i_unit
                    })
                    .collect();
                bloch_k.clear();
                res
            })
            .collect();
        for part in partials {
            for (dst, src) in totals.iter_mut().zip(part) {
                *dst += src;
            }
        }
    }
    totals
}

/// Evaluate the King–Smith–Vanderbilt Berry-phase polarization of a converged collinear `NAO-AE`
/// state on a regular string mesh `size = [n1, n2, n3]`.
pub fn polarization_from_state<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    basis: &Basis,
    solid: &Solid<R>,
    state: &State<R>,
    size: [usize; 3],
) -> Result<Polarization> {
    problem.require_periodic("the Berry-phase polarization")?;
    if size.iter().any(|&n| n < 2) {
        return Err(invalid(format!(
            "Berry-phase polarization requires at least 2 k-points along every reciprocal axis; got {size:?}"
        )));
    }
    if problem.options.charge.abs() > 1e-10 {
        return Err(invalid(
            "a charged crystal cell has no well-defined Berry polarization",
        ));
    }
    let occ_counts = occupied_counts(state)?;
    let channels = state.channels;

    // Obtain AO Bloch coefficients C(k) on the full regular `size` mesh.
    let owned_mesh_solid: Option<Solid<R>>;
    let (mesh_solid, coeffs): (&Solid<R>, Vec<Vec<Matrix<R>>>) =
        if solid_matches_regular_mesh(solid, size) {
            let nk = solid.kpoints.len();
            let by_ch = (0..channels)
                .map(|ch| {
                    (0..nk)
                        .map(|k| state.coefficients[ch * nk + k].clone())
                        .collect()
                })
                .collect();
            (solid, by_ch)
        } else {
            let cell = Cell::new(problem.cell)?;
            let level = basis
                .atomic_grid
                .ok_or_else(|| invalid("the periodic engine takes the NAO-AE basis"))?;
            let levels = problem
                .numbers
                .iter()
                .map(|&z| Level::preset(level, z))
                .collect::<Result<Vec<_>>>()?;
            let s = Solid::<R>::with_kpoints(
                ctx,
                basis,
                &cell,
                (&problem.numbers, &solid.charges),
                &problem.positions,
                &levels,
                regular_mesh_points(size),
            )?;
            let states = s.bloch_states(state)?;
            let by_ch = states
                .into_iter()
                .map(|ch| ch.into_iter().map(|(_, c)| c).collect())
                .collect();
            owned_mesh_solid = Some(s);
            (owned_mesh_solid.as_ref().unwrap(), by_ch)
        };

    let cell = &mesh_solid.grid.cell;
    let tol = link_tolerance::<R>();
    let mut phases = vec![[0.0f64; 3]; channels];
    let mut spread = [0.0f64; 3];
    let mut minimum = f64::INFINITY;

    for dir in 0..3 {
        let [t0, t1] = match dir {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        };
        let n_dir = size[dir];
        let dk_cart: [f64; 3] = std::array::from_fn(|a| cell.b[dir][a] / n_dir as f64);

        // Build all consecutive link index pairs along direction `dir`.
        let n_strings = size[t0] * size[t1];
        let mut pairs = Vec::with_capacity(n_strings * n_dir);
        for i0 in 0..size[t0] {
            for i1 in 0..size[t1] {
                for step in 0..n_dir {
                    let mut p1 = [0usize; 3];
                    p1[t0] = i0;
                    p1[t1] = i1;
                    p1[dir] = step;
                    let mut p2 = p1;
                    p2[dir] = (step + 1) % n_dir;
                    pairs.push((mesh_idx(size, p1), mesh_idx(size, p2)));
                }
            }
        }
        let s_links = overlap_links_for_direction(mesh_solid, &pairs, dk_cart);

        for ch in 0..channels {
            let n_occ = occ_counts[ch];
            if n_occ == 0 {
                phases[ch][dir] = 0.0;
                continue;
            }
            let mut string_phases: Vec<R> = Vec::with_capacity(n_strings);
            for s_idx in 0..n_strings {
                let mut m_links: Vec<Matrix<R>> = Vec::with_capacity(n_dir);
                for step in 0..n_dir {
                    let flat = s_idx * n_dir + step;
                    let (k1, k2) = pairs[flat];
                    let c1 = coeffs[ch][k1].columns(0, n_occ);
                    let c2 = coeffs[ch][k2].columns(0, n_occ);
                    let m_mat = c1.adjoint() * &s_links[flat] * c2;
                    m_links.push(m_mat);
                }
                let (phase, smallest) = links::string_phase(&m_links, tol)?;
                minimum = minimum.min(smallest.report());
                string_phases.push(phase);
            }
            let (mean, sp) = links::circular_average(&string_phases)?;
            phases[ch][dir] = mean.report();
            spread[dir] = spread[dir].max(sp.report());
        }
    }

    // `assemble` expects lattice vectors as columns: `lattice[(cart, vec)]`.
    let lattice = Matrix3::from_fn(|cart, vec| problem.cell[vec][cart]);
    let mut pol = assemble(
        lattice,
        &problem.positions,
        &solid.charges,
        state.degeneracy,
        phases,
    )?;
    pol.size = size;
    pol.spread = spread;
    pol.warnings = spread_warnings(spread, size);
    pol.minimum = minimum;
    Ok(pol)
}

/// Evaluate Berry-phase polarization from a converged [`Held`] state.
pub fn polarization_from_held<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    held: &Held<R>,
    size: [usize; 3],
) -> Result<Polarization> {
    match held {
        Held::Collinear {
            basis,
            solid,
            state,
        } => polarization_from_state(ctx, problem, basis, solid, state, size),
        Held::Spinor { .. } => Err(mandacaru_math::Error::Unsupported(
            "Berry-phase polarization for spinor NAO-AE crystals is not yet implemented".into(),
        )),
        Held::Folded { .. } | Held::Refold { .. } => Err(mandacaru_math::Error::Unsupported(
            "Berry-phase polarization for k-mesh folded hybrid NAO-AE crystals requires an unreduced mesh".into(),
        )),
    }
}

/// Solve a periodic `NAO-AE` crystal and evaluate its Berry-phase polarization on `size`.
pub fn polarization<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    size: [usize; 3],
) -> Result<Polarization> {
    let (output, held) = solve_kept::<R>(ctx, problem)?;
    if !output.converged {
        return Err(invalid("periodic NAO-AE SCF did not converge"));
    }
    polarization_from_held(ctx, problem, &held, size)
}

pub(crate) fn folded_delta_polarization(
    ground: &Polarization,
    plus: &Polarization,
    minus: &Polarization,
) -> Result<[f64; 3]> {
    let mut delta_coords = [0.0f64; 3];
    for j in 0..3 {
        let dp = plus.raw[j] - ground.raw[j];
        let dp_folded = dp - dp.round();
        let dm = minus.raw[j] - ground.raw[j];
        let dm_folded = dm - dm.round();
        if dp_folded.abs() > QUARTER || dm_folded.abs() > QUARTER {
            return Err(invalid(format!(
                "polarization change along reciprocal axis {j} exceeded a quarter quantum \
                 (dp={dp_folded:+.4}, dm={dm_folded:+.4}); reduce the displacement step"
            )));
        }
        delta_coords[j] = dp_folded - dm_folded;
    }
    Ok(ground.cartesian(delta_coords))
}

fn displaced_problem(base: &Problem, atom: usize, axis: usize, delta: f64) -> Problem {
    let mut p = base.clone();
    p.positions[atom][axis] += delta;
    // Displacement lowers crystal symmetry; disable symmetry reduction on the displaced cell
    // so the perturbed SCF converges cleanly in the displaced configuration.
    p.options.symmetry = false;
    p.options.save_state = None;
    p.options.load_state = None;
    p
}

/// Compute Born effective charge tensors $Z^*_{\kappa,\alpha\beta} = \Omega \, \partial P_\alpha / \partial u_{\kappa\beta}$
/// for a periodic `NAO-AE` crystal via central finite differences of the Berry-phase polarization.
pub fn born_effective_charges<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &PeriodicBornRequest,
) -> Result<PeriodicBornResult> {
    problem.require_periodic("Born effective charges")?;
    let h = request.displacement;
    if !(h.is_finite() && h > 0.0 && h <= MAX_DISPLACEMENT) {
        return Err(invalid(format!(
            "displacement step must be finite and in (0, {MAX_DISPLACEMENT}] Bohr"
        )));
    }
    let natoms = problem.numbers.len();
    if natoms == 0 {
        return Err(invalid("crystal has no atoms"));
    }
    let size = request.berry_mesh.unwrap_or(problem.options.mesh);
    if size.iter().any(|&n| n < 2) {
        return Err(invalid(format!(
            "Berry-phase Born charges require a k-mesh with at least 2 points per axis; got {size:?}"
        )));
    }

    let (ground_out, ground_held) = solve_kept::<R>(ctx, problem)?;
    if !ground_out.converged {
        return Err(invalid("equilibrium periodic NAO-AE SCF did not converge"));
    }
    let ground_pol = polarization_from_held(ctx, problem, &ground_held, size)?;
    let volume = ground_pol.volume;

    // Detect crystal space group via the single canonical owner (`space_group::detect`)
    // when symmetry reduction is requested.
    let lattice_cols = Matrix3::from_fn(|cart, vec| problem.cell[vec][cart]);
    let inv_lattice = lattice_cols
        .try_inverse()
        .ok_or_else(|| invalid("singular crystal lattice"))?;
    let fractional: Vec<[f64; 3]> = problem
        .positions
        .iter()
        .map(|p| {
            let f = inv_lattice * Vector3::from(*p);
            [f[0], f[1], f[2]]
        })
        .collect();
    let labels: Vec<u32> = problem.numbers.iter().map(|&z| u32::from(z)).collect();

    // Map each atom to `(representative_atom, cartesian_rotation_from_rep_to_atom)`.
    let mut atom_rep: Vec<(usize, Matrix3<f64>)> =
        (0..natoms).map(|a| (a, Matrix3::identity())).collect();
    let mut reps: Vec<usize> = (0..natoms).collect();

    if request.symmetry_reduce {
        let structure = Structure::from_columns(lattice_cols, &fractional, &labels);
        let detection =
            space_group::detect(ctx, &structure, &Magnetism::None, Tolerances::default())?;
        let ops = &detection.operations;
        let cart_rots: Vec<Matrix3<f64>> = ops
            .rotations
            .iter()
            .map(|r| {
                let rf = r.map(|v| v as f64);
                lattice_cols * rf * inv_lattice
            })
            .collect();
        let mut assigned = vec![false; natoms];
        reps.clear();
        for a in 0..natoms {
            if assigned[a] {
                continue;
            }
            reps.push(a);
            assigned[a] = true;
            atom_rep[a] = (a, Matrix3::identity());
            for (op_idx, &(rot_idx, _)) in ops.op_factors.iter().enumerate() {
                let target = ops.representative_maps[rot_idx][a];
                if !assigned[target] {
                    assigned[target] = true;
                    atom_rep[target] = (a, cart_rots[op_idx]);
                }
            }
        }
    }

    let mut charges = vec![[[0.0f64; 3]; 3]; natoms];
    let mut perturbed_runs = 0usize;

    for &rep in &reps {
        let mut z_rep = [[0.0f64; 3]; 3];
        for beta in 0..3 {
            let pp = displaced_problem(problem, rep, beta, h);
            let pm = displaced_problem(problem, rep, beta, -h);

            let (out_p, held_p) = solve_kept::<R>(ctx, &pp)?;
            if !out_p.converged {
                return Err(invalid(format!(
                    "displaced SCF (+{h} Bohr on atom {rep} axis {beta}) did not converge"
                )));
            }
            if (out_p.magnetic_moment - ground_out.magnetic_moment).abs() > MAGNETIZATION_TOLERANCE
            {
                return Err(invalid(
                    "magnetic moment jumped under atomic displacement; reduce displacement step",
                ));
            }
            let pol_p = polarization_from_held(ctx, &pp, &held_p, size)?;

            let (out_m, held_m) = solve_kept::<R>(ctx, &pm)?;
            if !out_m.converged {
                return Err(invalid(format!(
                    "displaced SCF (-{h} Bohr on atom {rep} axis {beta}) did not converge"
                )));
            }
            if (out_m.magnetic_moment - ground_out.magnetic_moment).abs() > MAGNETIZATION_TOLERANCE
            {
                return Err(invalid(
                    "magnetic moment jumped under atomic displacement; reduce displacement step",
                ));
            }
            let pol_m = polarization_from_held(ctx, &pm, &held_m, size)?;
            perturbed_runs += 2;

            let delta_p = folded_delta_polarization(&ground_pol, &pol_p, &pol_m)?;
            for alpha in 0..3 {
                z_rep[alpha][beta] = volume * delta_p[alpha] / (2.0 * h);
            }
        }
        charges[rep] = z_rep;
    }

    // Expand representative tensors to symmetry-equivalent atoms via `Z*(b) = R Z*(a) R^T`.
    if request.symmetry_reduce {
        for a in 0..natoms {
            let (rep, rot) = atom_rep[a];
            if rep == a {
                continue;
            }
            let z_rep = Matrix3::from_fn(|i, j| charges[rep][i][j]);
            let z_rot = rot * z_rep * rot.transpose();
            charges[a] = std::array::from_fn(|i| std::array::from_fn(|j| z_rot[(i, j)]));
        }
        // Symmetrize each atom's tensor under its site stabilizer subgroup for exact symmetry.
        let structure = Structure::from_columns(lattice_cols, &fractional, &labels);
        let detection =
            space_group::detect(ctx, &structure, &Magnetism::None, Tolerances::default())?;
        let ops = &detection.operations;
        let cart_rots: Vec<Matrix3<f64>> = ops
            .rotations
            .iter()
            .map(|r| lattice_cols * r.map(|v| v as f64) * inv_lattice)
            .collect();
        let raw = charges.clone();
        for a in 0..natoms {
            let mut acc = Matrix3::<f64>::zeros();
            let mut count = 0usize;
            for (op_idx, &(rot_idx, _)) in ops.op_factors.iter().enumerate() {
                let target = ops.representative_maps[rot_idx][a];
                if target == a {
                    let z = Matrix3::from_fn(|i, j| raw[a][i][j]);
                    let r = cart_rots[op_idx];
                    acc += r * z * r.transpose();
                    count += 1;
                }
            }
            if count > 0 {
                acc /= count as f64;
                charges[a] = std::array::from_fn(|i| std::array::from_fn(|j| acc[(i, j)]));
            }
        }
    }

    let sum_rule = acoustic_sum_rule(&charges);
    let corrected = request.impose_asr.then(|| impose_asr(&charges));
    Ok(PeriodicBornResult {
        charges,
        corrected,
        sum_rule,
        displacement: h,
        berry_mesh: size,
        volume,
        polarization: ground_pol.vector,
        perturbed_runs,
    })
}
