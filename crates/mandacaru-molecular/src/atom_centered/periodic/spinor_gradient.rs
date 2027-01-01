//! The analytic forces and stress of a converged spinor (noncollinear, spin-orbit) crystal on the
//! atom-centered grid: the spinor version of [`super::gradient`].
//!
//! At the converged spinors the derivative of the energy with respect to an atom is that of the
//! functional at fixed coefficients with the orthonormality term (the energy-weighted overlap).
//! Per point and band the two components `psi_s` of the spinor and their gradients give the
//! charge, the kinetic term with the scalar-relativistic kernel `k`, the `2 x 2` potential
//! `W = v_0 + sum_c v_c sigma_c` and flux `U_a = u_0a + sum_c u_ca sigma_c` of the four-component
//! functional, and the spin-orbit density `sum_c Im[psi^+ sigma_c (G x grad psi)_c]` with
//! `G = grad K = k^2 grad V / (4 c^2)`. The basis images move (value, gradient and Hessian of
//! every function in reach, with its Bloch phase), the points move with their owner, `G` and `k`
//! follow the free-atom potentials of the atoms (their gradients and Hessians), the partition
//! weights move among the lattice images, and the Ewald repulsion of the nuclei is added. The sums
//! over the irreducible k-points are completed by the average over the group.
use super::bloch;
use super::gradient::{
    k_mesh_sets, nuclear_repulsion_forces, nuclear_repulsion_virial, sorted_images_by_atom,
    weight_derivatives_into, Part, SweepSet, WeightScratch,
};
use super::grid::PeriodicGrid;
use super::solid::{Solid, SpinorState};
use crate::real::MolecularReal;
use mandacaru_basis::{zora_kernel_slope, zora_source, zora_source_hessian, Basis, TWO_C2};
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

type C<R> = Complex<R>;
type Bands<R> = (DMatrix<R>, DMatrix<R>);

/// The Levi-Civita triples `(c, i, j, sign)` of `(K x v)_c = eps_cij K_i v_j`.
const CROSS: [(usize, usize, usize, f64); 6] = [
    (0, 1, 2, 1.),
    (1, 2, 0, 1.),
    (2, 0, 1, 1.),
    (0, 2, 1, -1.),
    (1, 0, 2, -1.),
    (2, 1, 0, -1.),
];

fn scaled<R: MolecularReal>(z: C<R>, s: R) -> C<R> {
    C::new(z.re * s, z.im * s)
}

fn zero<R: MolecularReal>() -> C<R> {
    C::new(R::ZERO, R::ZERO)
}

/// `sigma_c y` for the Pauli matrix `c` (x, y, z) acting on the two components of `y`.
fn pauli<R: MolecularReal>(c: usize, y: [C<R>; 2]) -> [C<R>; 2] {
    let i = C::new(R::ZERO, R::ONE);
    match c {
        0 => [y[1], y[0]],
        1 => [-(i * y[1]), i * y[0]],
        _ => [y[0], -y[1]],
    }
}

/// `(s_0 + sum_c s_c sigma_c) y`.
fn matrix_times<R: MolecularReal>(s: [R; 4], y: [C<R>; 2]) -> [C<R>; 2] {
    let mut out = [scaled(y[0], s[0]), scaled(y[1], s[0])];
    for c in 0..3 {
        let p = pauli(c, y);
        out[0] += scaled(p[0], s[c + 1]);
        out[1] += scaled(p[1], s[c + 1]);
    }
    out
}

/// Whether a level of `state` is partly occupied next to an empty or fuller one of (nearly) the
/// same energy: the aufbau then picks one combination of a multiplet, which the space group does
/// not map onto itself.
fn splits_a_multiplet<R: MolecularReal>(state: &SpinorState<R>) -> bool {
    state
        .occupations
        .iter()
        .zip(&state.eigenvalues)
        .any(|(f, e)| {
            f.windows(2).zip(e.windows(2)).any(|(f, e)| {
                (f[0] - f[1]).report().abs() > 1e-8 && (e[1] - e[0]).report().abs() < 1e-5
            })
        })
}

/// What one pass of the sweep needs besides the state.
struct Prep<R: MolecularReal> {
    gradient: bool,
    nuclear_fields: Vec<Vec<[R; 3]>>,
    hartree_fields: Vec<Vec<[R; 3]>>,
    /// The nuclear and Hartree fields contracted with the density (float64); the dense
    /// fields above are then empty.
    sources: Option<super::ewald::ForceSources<R>>,
    used: Vec<Vec<usize>>,
    wf: Vec<Vec<R>>,
    comp: Vec<[DMatrix<C<R>>; 2]>,
    exact: Option<super::exchange::Terms<R>>,
    hubbard_z: Option<Vec<DMatrix<C<R>>>>,
}

/// The forces (Hartree/Bohr) and, when asked, the stress `(1/V) dE/d eps` (Hartree/Bohr^3) of the
/// converged spinor `state`.
pub fn derivatives<R: MolecularReal>(
    solid: &Solid<R>,
    state: &SpinorState<R>,
    basis: &Basis,
    stress: bool,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    derivatives_passes(solid, &[(state, Part::All)], basis, stress, None, true)
}

/// The derivative of `tr[D h_so]` at fixed coefficients for the Hermitian density `density`
/// (`2m x 2m`, spin-blocked) of a Gamma crystal: the spin-orbit term of [`derivatives`] alone, on
/// the pseudo-state whose bands are the eigenvectors of `D` and its eigenvalues the occupations.
/// The other terms of the energy come from the collinear passes on the charge density
/// ([`super::solid::Solid::variational_forces`]).
pub(super) fn spin_orbit_derivatives<R: MolecularReal>(
    solid: &Solid<R>,
    density: &DMatrix<C<R>>,
    basis: &Basis,
    stress: bool,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    let n = solid.grid.len();
    if solid.kernel.is_empty() {
        let atoms = solid.grid.rules.len();
        return Ok((vec![[0.; 3]; atoms], stress.then_some([[0.; 3]; 3])));
    }
    let (values, vectors) = mandacaru_math::linalg::eigen(
        (density + density.adjoint()).map(|z| scaled(z, R::constant(0.5))),
    )?;
    let zeros = || vec![R::ZERO; n];
    let state = SpinorState {
        occupations: vec![values.as_slice().to_vec()],
        eigenvalues: vec![vec![R::ZERO; values.len()]],
        coefficients: vec![vectors],
        hartree: zeros(),
        potential: (0..4).map(|_| zeros()).collect(),
        flux: vec![],
        energy_density: zeros(),
        adjoint_density: zeros(),
        tau: vec![],
        magnetic: true,
        exchange_fraction: 0.,
        exchange_omega: 0.,
        nonlocal_b: None,
        nonlocal_reach: 0.,
        total_gradient: vec![],
        solvation: None,
    };
    derivatives_passes(
        solid,
        &[(&state, Part::SpinOrbit)],
        basis,
        stress,
        Some([[0.; 3]; 3]),
        false,
    )
}

/// [`derivatives`] of one or several passes in one sweep of the grid, each a state and the
/// [`Part`] of the energy it differentiates (see [`super::gradient::derivatives_sweep`], whose
/// conventions this follows: the image loop is linear in the per-point vectors of the passes, and
/// several passes take the strain derivative of what the sweep does not see from
/// `explicit_virial`).
pub(super) fn derivatives_passes<R: MolecularReal>(
    solid: &Solid<R>,
    passes: &[(&SpinorState<R>, Part)],
    basis: &Basis,
    stress: bool,
    explicit_virial: Option<[[f64; 3]; 3]>,
    symmetric: bool,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    let whole = passes.len() == 1 && passes[0].1 == Part::All;
    if stress && !whole && explicit_virial.is_none() {
        return Err(crate::invalid(
            "the stress of a part of the energy is not built",
        ));
    }
    let grid: &PeriodicGrid<R> = &solid.grid;
    let atoms = grid.rules.len();
    let m = basis.orbitals.len();
    let nk = solid.kpoints.len();
    let n = grid.len();
    // The points the sweep visits: on a space group (the antiunitary operations of a magnetic one
    // included: the energy densities, the forces and the stress are even under time reversal)
    // whose k-points are their own stars, the irreducible points with their orbit weights (the
    // group average below completes the tensors); every point otherwise.
    let sweep: Option<&super::grid::Symmetric> = solid.symmetry_table().filter(|_| {
        symmetric
                && solid.kpoints.len() == solid.full_kpoints.len()
                && passes.iter().all(|(state, _)| !splits_a_multiplet(state))
                // As in the collinear sweep: the exact exchange on a k mesh visits every point.
                && !((solid.exact_on_mesh() || solid.fit_on_mesh())
                    && passes.iter().any(|(s, _)| s.exchange_fraction > 0.))
    });
    // A k mesh of the group: the blocks whose little group the spinors keep sweep the points
    // irreducible under it (antiunitary operations included), and the terms of the whole density
    // sweep the irreducible points of the space group on the density of the bands.
    let split = (sweep.is_none()
        && whole
        && symmetric
        && solid.symmetry_table().is_some()
        && passes[0].0.exchange_fraction == 0.
        && !solid.has_hubbard()
        && solid.flip.is_none())
    .then(|| solid.active_k_groups_spinor(&passes[0].0.coefficients, &passes[0].0.occupations))
    .filter(|active| active.iter().any(|g| g.is_some()));
    let bands_rho: Option<Vec<R>> = split.as_ref().map(|active| {
        solid.spinor_bands_density(&passes[0].0.coefficients, &passes[0].0.occupations, active)
    });
    let gsym: Option<&super::grid::Symmetric> = if split.is_some() {
        solid.symmetry_table()
    } else {
        sweep
    };
    let sets: Vec<SweepSet<'_>> = match &split {
        None => vec![SweepSet {
            sym: sweep,
            blocks: (0..nk).collect(),
            global: true,
        }],
        Some(active) => {
            let little: Vec<_> = active
                .iter()
                .map(|entry| entry.as_ref().map(|(kg, _)| *kg))
                .collect();
            k_mesh_sets(
                solid.symmetry_table().expect("a split sweep has a group"),
                &little,
                1,
            )
        }
    };
    let relativistic = !solid.kernel.is_empty();
    // A point moves with its owner atom, so the terms of the owner's own functions, kernel and
    // fields cancel exactly between the two derivative accumulators. float32 drops them: each is
    // huge near a heavy nucleus and their rounding would be the force. float64 keeps both sums.
    let cancel_own = std::mem::size_of::<R>() == 4;
    let two = R::constant(2.);
    let half = R::constant(0.5);
    let ctx_radius: Vec<f64> = basis
        .orbitals
        .iter()
        .map(|o| match &o.radial {
            mandacaru_basis::Radial::Numerical(t) => t.radius(),
            _ => f64::INFINITY,
        })
        .collect();
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
    for (o, orbital) in basis.orbitals.iter().enumerate() {
        by_atom[orbital.atom].push(o);
    }
    let largest: Vec<f64> = (0..atoms)
        .map(|a| {
            let r = by_atom[a].iter().map(|&o| ctx_radius[o]).fold(0., f64::max);
            match basis.zora.get(a) {
                Some(Some(v)) => r.max(v.radius()),
                _ => r,
            }
        })
        .collect();
    let field: Vec<[f64; 3]> = bloch::zora_gradient(basis, grid);
    let preps: Vec<Prep<R>> = passes
        .iter()
        .map(|&(state, part)| {
            let gradient = state
                .flux
                .first()
                .is_some_and(|f| f.iter().all(|c| c.len() == n));
            let sources = solid.es.force_sources(
                grid,
                part.nuclear().then_some(&solid.charges[..]),
                part.hartree().then_some(&state.adjoint_density[..]),
                gsym,
            );
            let nuclear_fields = if sources.is_some() {
                vec![]
            } else if part.nuclear() {
                solid.es.nuclear_fields_at(grid, &solid.charges, gsym)
            } else {
                vec![vec![[R::ZERO; 3]; n]; atoms]
            };
            let hartree_fields = if sources.is_some() {
                vec![]
            } else if part.hartree() {
                solid
                    .es
                    .hartree_fields_at(grid, &state.adjoint_density, gsym)
            } else {
                vec![vec![[R::ZERO; 3]; n]; atoms]
            };
            // The bands in use of each k-point with their weights, split into the two spinor
            // components.
            let used: Vec<Vec<usize>> = (0..nk)
                .map(|k| {
                    (0..state.coefficients[k].ncols())
                        .filter(|&i| state.occupations[k][i].mag() > R::constant(1e-14))
                        .collect()
                })
                .collect();
            let wf: Vec<Vec<R>> = (0..nk)
                .map(|k| {
                    used[k]
                        .iter()
                        .map(|&i| R::constant(solid.kpoints[k].weight) * state.occupations[k][i])
                        .collect()
                })
                .collect();
            let comp: Vec<[DMatrix<C<R>>; 2]> = (0..nk)
                .map(|k| {
                    std::array::from_fn(|s| {
                        DMatrix::from_fn(m, used[k].len(), |a, i| {
                            state.coefficients[k][(s * m + a, used[k][i])]
                        })
                    })
                })
                .collect();
            // The exact exchange of a hybrid: the action of the operator on the bands, the
            // explicit fields of the pair potentials and the strain derivative of its image sums.
            let exact = if state.exchange_fraction != 0. {
                Some(solid.spinor_exchange_terms(
                    &state.coefficients,
                    &state.occupations,
                    (state.exchange_fraction, state.exchange_omega),
                    sweep,
                    stress,
                )?)
            } else {
                None
            };
            // The overlap response of the `+U` energy (`dE_U = sum tr[Z dS]` per k-point): it
            // joins the energy-weighted density with the opposite sign.
            let hubbard_z = if part == Part::All {
                solid.hubbard_spinor_response(
                    &state.coefficients,
                    &state.occupations,
                    state.exchange_fraction,
                    state.magnetic,
                )?
            } else {
                None
            };
            Ok(Prep {
                gradient,
                nuclear_fields,
                hartree_fields,
                sources,
                used,
                wf,
                comp,
                exact,
                hubbard_z,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let sorted_images = sorted_images_by_atom(grid);
    let chunk = 256;
    // A chunk's gradient and tensor, and per pass the weighted density at its points (empty
    // where the fields are dense).
    type Out<R> = (Vec<[R; 3]>, [[R; 3]; 3], Vec<Vec<R>>);
    let tasks: Vec<(usize, usize)> = sets
        .iter()
        .enumerate()
        .flat_map(|(s, set)| {
            let points = set.sym.map_or(n, |y| y.irr.len());
            (0..points.div_ceil(chunk)).map(move |c| (s, c))
        })
        .collect();
    let parts: Vec<Result<Out<R>>> = tasks
        .into_par_iter()
        .map_init(
            || WeightScratch::new(grid.images.len()),
            |weight_scratch, (set_index, block_index)| {
            solid.ctx.check_cancelled()?;
            let set = &sets[set_index];
            let sweep = set.sym;
            let np = sweep.map_or(n, |s| s.irr.len());
            let mut in_set = vec![false; nk];
            set.blocks.iter().for_each(|&b| in_set[b] = true);
            let first = block_index * chunk;
            let count = chunk.min(np - first);
            let mut dedr = vec![[R::ZERO; 3]; atoms];
            let mut dedr_other = vec![[R::ZERO; 3]; atoms];
            let mut vir = [[R::ZERO; 3]; 3];
            let chunk_pts: Vec<usize> = match sweep {
                Some(s) => s.irr[first..first + count]
                    .iter()
                    .map(|&p| p as usize)
                    .collect(),
                None => (first..first + count).collect(),
            };
            let real = solid.bloch.eval_real(grid, &chunk_pts, true);
            let mut k_chunk: Vec<Option<bloch::Bloch<R>>> = (0..nk).map(|_| None).collect();
            for k in 0..nk {
                if in_set[k] || preps.iter().any(|p| p.hubbard_z.is_some()) {
                    let mut buf = bloch::Bloch::zeros([0.; 3], 0, 0, false, false);
                    solid.bloch.project_k(&real, k, &mut buf);
                    k_chunk[k] = Some(buf);
                }
            }
            // Band values and gradients of both components at the chunk, per pass and k-point.
            let mut psi: Vec<Vec<[Bands<R>; 2]>> = vec![];
            let mut dpsi: Vec<Vec<[[Bands<R>; 3]; 2]>> = vec![];
            for prep in &preps {
                let mut values: Vec<[Bands<R>; 2]> = vec![];
                let mut slopes: Vec<[[Bands<R>; 3]; 2]> = vec![];
                for k in 0..nk {
                    if !in_set[k] {
                        values.push(std::array::from_fn(|_| {
                            (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0))
                        }));
                        slopes.push(std::array::from_fn(|_| {
                            std::array::from_fn(|_| (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)))
                        }));
                        continue;
                    }
                    let bl = k_chunk[k].as_ref().expect("k chunk built");
                    values.push(std::array::from_fn(|s| bl.value.bands(&prep.comp[k][s])));
                    slopes.push(std::array::from_fn(|s| {
                        std::array::from_fn(|a| bl.gradient[a].bands(&prep.comp[k][s]))
                    }));
                }
                psi.push(values);
                dpsi.push(slopes);
            }
            // The `+U` overlap response at the chunk: the Bloch sums of every function and
            // `Z conj(phi)` per k-point.
            type Sums<R> = Vec<(DMatrix<C<R>>, DMatrix<C<R>>)>;
            let hubbard_sums: Vec<Option<Sums<R>>> = preps
                .iter()
                .map(|prep| {
                    prep.hubbard_z.as_ref().map(|z| {
                        (0..nk)
                            .map(|k| {
                                let value = &k_chunk[k].as_ref().expect("k chunk built").value;
                                let phi = DMatrix::from_fn(m, count, |i, g| {
                                    C::new(
                                        value.re[(i, g)],
                                        value.im.as_ref().map_or(R::ZERO, |im| im[(i, g)]),
                                    )
                                });
                                let conjugate = phi.map(|v| v.conj());
                                let zphi = &z[k] * conjugate;
                                (phi, zphi)
                            })
                            .collect()
                    })
                })
                .collect();
            // The reciprocal part of the total field of the atoms at the chunk's points.
            let totals: Vec<Option<&[[R; 3]]>> = preps
                .iter()
                .map(|p| {
                    let source = p.sources.as_ref().filter(|_| set.global);
                    source.map(|s| s.total_fields(first, count))
                })
                .collect();
            let mut weighted: Vec<Vec<R>> = vec![vec![]; preps.len()];
            let mut near = super::ewald::NearScratch::new(solid.es.lmax, atoms);
            for g in 0..count {
                // The position in the sweep (the index of the fields) and the grid point.
                let pos = first + g;
                let point = sweep.map_or(pos, |s| s.irr[pos] as usize);
                let owner = grid.owner[point] as usize;
                let p = grid.points[point];
                // An irreducible point stands for its whole orbit.
                let orbit = sweep.map_or(1., |s| s.mult[pos]);
                let w = grid.weight[point] * R::constant(orbit);
                let kernel_g = if relativistic {
                    solid.kernel[point]
                } else {
                    R::ONE
                };
                let mut xs: Vec<Vec<C<R>>> = vec![vec![zero(); m]; nk];
                let mut ys: Vec<[Vec<C<R>>; 3]> = (0..nk)
                    .map(|_| std::array::from_fn(|_| vec![zero(); m]))
                    .collect();
                let mut q = [R::ZERO; 3];
                // Per pass: density, kinetic, overlap and spin-orbit sums and the nuclear field.
                let mut per_pass: Vec<(R, R, R, R, R)> = Vec::with_capacity(passes.len());
                for (ip, &(state, part)) in passes.iter().enumerate() {
                    let prep = &preps[ip];
                    let pass_kernel = if part.kernel() { kernel_g } else { R::ZERO };
                    let nuclear_g = if part.nuclear() {
                        solid.es.nuclear[point]
                    } else {
                        R::ZERO
                    };
                    // The potential (charge channel with the Hartree and nuclear fields) and flux.
                    let s_pot: [R; 4] = [
                        state.potential[0][point] + state.hartree[point] + nuclear_g,
                        state.potential[1][point],
                        state.potential[2][point],
                        state.potential[3][point],
                    ];
                    let flux: [[R; 4]; 3] = std::array::from_fn(|a| {
                        std::array::from_fn(|c| {
                            if prep.gradient {
                                state.flux[c][a][point]
                            } else {
                                R::ZERO
                            }
                        })
                    });
                    // G = grad K at the point (K = k / 2).
                    let gvec: [R; 3] = if relativistic && part.spin_orbit() {
                        let scale = kernel_g * kernel_g * R::constant(0.5 / TWO_C2);
                        std::array::from_fn(|a| scale * R::constant(field[point][a]))
                    } else {
                        [R::ZERO; 3]
                    };
                    let tpot: Option<[R; 4]> = if state.tau.is_empty() {
                        None
                    } else {
                        Some(std::array::from_fn(|c| state.tau[c][point]))
                    };
                    let (mut rho_g, mut kin, mut ovl, mut e_so) =
                        (R::ZERO, R::ZERO, R::ZERO, R::ZERO);
                    for b in 0..nk {
                        if !in_set[b] {
                            continue;
                        }
                        for (i, &band) in prep.used[b].iter().enumerate() {
                            let f = prep.wf[b][i];
                            let eps = state.eigenvalues[b][band];
                            let v: [C<R>; 2] = std::array::from_fn(|s| {
                                C::new(psi[ip][b][s].0[(g, i)], psi[ip][b][s].1[(g, i)])
                            });
                            let dv: [[C<R>; 2]; 3] = std::array::from_fn(|a| {
                                std::array::from_fn(|s| {
                                    let d = &dpsi[ip][b][s][a];
                                    C::new(d.0[(g, i)], d.1[(g, i)])
                                })
                            });
                            let density = v[0].norm_sqr() + v[1].norm_sqr();
                            rho_g += f * density;
                            ovl += f * eps * density;
                            for a in 0..3 {
                                kin += half * f * (dv[a][0].norm_sqr() + dv[a][1].norm_sqr());
                            }
                            // The action on the band: potential, flux through the gradient, energy.
                            let mut z = matrix_times(s_pot, v);
                            for a in 0..3 {
                                let u = matrix_times(flux[a], dv[a]);
                                z[0] += u[0];
                                z[1] += u[1];
                            }
                            z[0] -= scaled(v[0], eps);
                            z[1] -= scaled(v[1], eps);
                            if let Some(ex) = &prep.exact {
                                // The exchange operator acting on the band, both components.
                                for s in 0..2 {
                                    z[s] += C::new(
                                        ex.action[2 * b + s].0[(point, i)],
                                        ex.action[2 * b + s].1[(point, i)],
                                    );
                                }
                            }
                            let mut zy: [[C<R>; 2]; 3] = std::array::from_fn(|a| {
                                let u = matrix_times(flux[a], v);
                                let mut d = [
                                    scaled(dv[a][0], pass_kernel) + scaled(u[0], two),
                                    scaled(dv[a][1], pass_kernel) + scaled(u[1], two),
                                ];
                                if let Some(t) = tpot {
                                    let tw = matrix_times(t, dv[a]);
                                    d[0] += tw[0];
                                    d[1] += tw[1];
                                }
                                d
                            });
                            if relativistic && part.spin_orbit() {
                                // x_c = (G x grad psi)_c, X = sum_c sigma_c x_c,
                                // Y_b = sum G_i sigma_c psi.
                                let mut x = [[zero::<R>(); 2]; 3];
                                let mut y = [[zero::<R>(); 2]; 3];
                                for &(c, i_, j, sign) in &CROSS {
                                    let sg = R::constant(sign) * gvec[i_];
                                    for s in 0..2 {
                                        x[c][s] += scaled(dv[j][s], sg);
                                    }
                                    let sp = pauli(c, v);
                                    for s in 0..2 {
                                        y[j][s] += scaled(sp[s], sg);
                                    }
                                    // Q_i = sum Im[psi^+ sigma_c d_j psi].
                                    let sd = pauli(c, dv[j]);
                                    q[i_] += f
                                        * R::constant(sign)
                                        * (v[0].conj() * sd[0] + v[1].conj() * sd[1]).im;
                                }
                                let mut big = [zero::<R>(); 2];
                                for c in 0..3 {
                                    let t = pauli(c, x[c]);
                                    big[0] += t[0];
                                    big[1] += t[1];
                                }
                                e_so += f * (v[0].conj() * big[0] + v[1].conj() * big[1]).im;
                                // Z1 = -i X / 2 joins the action; Z2_b = i Y_b joins the
                                // gradient part.
                                let minus_i = C::new(R::ZERO, -R::ONE);
                                let plus_i = C::new(R::ZERO, R::ONE);
                                for s in 0..2 {
                                    z[s] += scaled(minus_i * big[s], half);
                                }
                                for a in 0..3 {
                                    for s in 0..2 {
                                        zy[a][s] += plus_i * y[a][s];
                                    }
                                }
                            }
                            for mu in 0..m {
                                let c = [prep.comp[b][0][(mu, i)], prep.comp[b][1][(mu, i)]];
                                let mut t = zero::<R>();
                                for s in 0..2 {
                                    t += c[s] * z[s].conj();
                                }
                                xs[b][mu] += scaled(t, f);
                                for a in 0..3 {
                                    let mut t = zero::<R>();
                                    for s in 0..2 {
                                        t += c[s] * zy[a][s].conj();
                                    }
                                    ys[b][a][mu] += scaled(t, f);
                                }
                            }
                        }
                    }
                    if let Some(ao) = prep.exact.as_ref().and_then(|ex| ex.ao.as_ref()) {
                        // A localized fit's action on the basis functions (both components share
                        // the spatial function).
                        for b in 0..nk {
                            if !in_set[b] {
                                continue;
                            }
                            let im = prep.exact.as_ref().and_then(|ex| ex.ao_im.as_ref());
                            for mu in 0..m {
                                let y = im.map_or(R::ZERO, |v| v[b][(point, mu)]);
                                xs[b][mu] += C::new(ao[b][(point, mu)], y);
                            }
                        }
                    }
                    if let Some(sums) = &hubbard_sums[ip] {
                        for (b, (phi, zphi)) in sums.iter().enumerate() {
                            for mu in 0..m {
                                // `xs` carries `-W` (the action holds `-eps v`): `W - Z` adds `Z`.
                                xs[b][mu] += zphi[(mu, g)];
                                ovl -= (phi[(mu, g)] * zphi[(mu, g)]).re;
                            }
                        }
                    }
                    per_pass.push((rho_g, kin, ovl, e_so, nuclear_g));
                }
                let kin: R = passes
                    .iter()
                    .zip(&per_pass)
                    .filter(|((_, part), _)| part.kernel())
                    .map(|(_, v)| v.1)
                    .sum();
                // The images: phase, gradient and Hessian of every function in reach, and the
                // kernel and spin-orbit field following the atom images.
                for at in 0..(if set.blocks.is_empty() { 0 } else { atoms }) {
                    let c = &grid.rules[at].center;
                    let delta: [f64; 3] =
                        std::array::from_fn(|k| grid.rules[owner].center[k] - c[k]);
                    for t in grid
                        .cell
                        .translations_around(delta, grid.rules[owner].reach + largest[at])
                    {
                        let qv: [f64; 3] = std::array::from_fn(|k| p[k] - t.vector[k]);
                        if let (true, Some(Some(potential))) = (relativistic, basis.zora.get(at)) {
                            let image: [f64; 3] =
                                std::array::from_fn(|k| grid.rules[at].center[k] + t.vector[k]);
                            let (_, dv) = zora_source(potential, p, image);
                            let hess = zora_source_hessian(potential, p, image);
                            let slope = zora_kernel_slope(kernel_g.report());
                            let dslope = 2. * kernel_g.report() * slope / TWO_C2;
                            for j in 0..3 {
                                let mut so = R::ZERO;
                                for i in 0..3 {
                                    let dg = 0.5
                                        * (-dslope * dv[j] * field[point][i] - slope * hess[i][j]);
                                    so += q[i] * R::constant(dg);
                                }
                                let term = w * (kin * R::constant(-slope * dv[j]) + so);
                                if !(cancel_own && at == owner) {
                                    dedr[at][j] += term;
                                    dedr_other[owner][j] -= term;
                                }
                                if stress {
                                    for l in 0..3 {
                                        let sep = image[l] - grid.rules[owner].center[l];
                                        vir[j][l] += term * R::constant(sep);
                                    }
                                }
                            }
                        }
                        for &o in &by_atom[at] {
                            let orbital = &basis.orbitals[o];
                            let d2: f64 =
                                (0..3).map(|k| (qv[k] - orbital.center[k]).powi(2)).sum();
                            if d2 > ctx_radius[o] * ctx_radius[o] {
                                continue;
                            }
                            let qr = qv.map(R::constant);
                            let Some((gr, hs)) = orbital.derivatives_in(qr) else {
                                return Err(crate::invalid(
                                    "the second derivatives of this basis function are not available",
                                ));
                            };
                            for &b in &set.blocks {
                                let k = &solid.kpoints[b];
                                let angle = 2.
                                    * PI
                                    * (0..3).map(|i| k.fraction[i] * t.n[i] as f64).sum::<f64>();
                                let e = C::new(R::constant(angle.cos()), R::constant(angle.sin()));
                                let xe = xs[b][o] * e;
                                let ye: [C<R>; 3] = std::array::from_fn(|i| ys[b][i][o] * e);
                                for j in 0..3 {
                                    let mut term = -two * (xe.re * gr[j]);
                                    for i in 0..3 {
                                        term -= ye[i].re * hs[i][j];
                                    }
                                    if !(cancel_own && orbital.atom == owner) {
                                        dedr[orbital.atom][j] += w * term;
                                        dedr_other[owner][j] -= w * term;
                                    }
                                    if stress {
                                        for l in 0..3 {
                                            let sep = grid.rules[at].center[l] + t.vector[l]
                                                - grid.rules[owner].center[l];
                                            vir[j][l] += w * term * R::constant(sep);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // The explicit fields of the nuclei and the Hartree potential, and the integrand
                // of the partition weights.
                let mut f_g = R::ZERO;
                for (ip, &(state, part)) in passes.iter().enumerate() {
                    let prep = &preps[ip];
                    let (rho_g, kin, ovl, e_so, nuclear_g) = per_pass[ip];
                    let pass_kernel = if part.kernel() { kernel_g } else { R::ZERO };
                    if !set.global {
                        // A block sweep of a k mesh: its own bands' terms only.
                        f_g += pass_kernel * kin + e_so - ovl;
                        continue;
                    }
                    // On a k mesh with block sweeps, the whole-density sweep takes the density of
                    // the bands.
                    let rho_g = bands_rho.as_ref().map_or(rho_g, |r| r[point]);
                    let wr = w * rho_g;
                    if let (Some(source), Some(total)) = (&prep.sources, &totals[ip]) {
                        let at = (pos, point);
                        solid
                            .es
                            .near_fields(grid, source, at, sweep.is_some(), &mut near);
                        weighted[ip].push(wr);
                        let mut field = total[g];
                        for &(a, fa) in near.entries() {
                            for j in 0..3 {
                                field[j] += fa[j];
                                dedr[a][j] -= wr * fa[j];
                            }
                        }
                        for j in 0..3 {
                            dedr_other[owner][j] += wr * field[j];
                        }
                    } else {
                        for j in 0..3 {
                            let (mut nuc_total, mut hart_total) = (R::ZERO, R::ZERO);
                            for a in (0..atoms).filter(|&a| !(cancel_own && a == owner)) {
                                nuc_total += prep.nuclear_fields[a][pos][j];
                                hart_total += prep.hartree_fields[a][pos][j];
                                dedr[a][j] -= wr * prep.nuclear_fields[a][pos][j]
                                    + half * wr * prep.hartree_fields[a][pos][j];
                            }
                            dedr_other[owner][j] += wr * nuc_total + half * wr * hart_total;
                        }
                    }
                    if let Some(solv) = &state.solvation {
                        for j in 0..3 {
                            dedr_other[owner][j] +=
                                wr * R::constant(solv.grad_v_solv_atom[point][j]);
                        }
                    }
                    if let Some(ex) = &prep.exact {
                        for j in 0..3 {
                            let mut sum = R::ZERO;
                            for a in (0..atoms).filter(|&a| !(cancel_own && a == owner)) {
                                sum += ex.field[a][point][j];
                                dedr[a][j] -= half * w * ex.field[a][point][j];
                            }
                            dedr_other[owner][j] += half * w * sum;
                        }
                    }
                    let v_solv_g = state
                        .solvation
                        .as_ref()
                        .map_or(R::ZERO, |s| R::constant(s.v_solv_atom[point]));
                    f_g += state.energy_density[point]
                        + prep.exact.as_ref().map_or(R::ZERO, |ex| ex.density[point])
                        + pass_kernel * kin
                        + (nuclear_g + state.hartree[point] + v_solv_g) * rho_g
                        + e_so
                        - ovl;
                }
                let factor = grid.weight_over_share(point, R::constant(orbit)) * f_g;
                for &(j, d) in weight_derivatives_into(
                    &grid.images,
                    &sorted_images[owner],
                    p,
                    owner,
                    weight_scratch,
                ) {
                    let a = grid.image_of[j] as usize;
                    for k in 0..3 {
                        dedr[a][k] += factor * R::constant(d[k]);
                        if stress {
                            for l in 0..3 {
                                let sep = grid.images[j][l] - grid.rules[owner].center[l];
                                vir[k][l] += factor * R::constant(d[k] * sep);
                            }
                        }
                    }
                }
            }
            for a in 0..atoms {
                for k in 0..3 {
                    dedr[a][k] += dedr_other[a][k];
                }
            }
            Ok((dedr, vir, weighted))
        },
        )
        .collect();
    let mut total = vec![[R::ZERO; 3]; atoms];
    let mut vir = [[R::ZERO; 3]; 3];
    let mut weighted: Vec<Vec<R>> = vec![vec![]; preps.len()];
    for part in parts {
        let (d, v, own) = part?;
        for (all, chunk) in weighted.iter_mut().zip(own) {
            all.extend(chunk);
        }
        for a in 0..atoms {
            for k in 0..3 {
                total[a][k] += d[a][k];
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                vir[i][j] += v[i][j];
            }
        }
    }
    // The terms of a density fit that the point sweep does not see.
    for ex in preps.iter().filter_map(|p| p.exact.as_ref()) {
        for (t, d) in total.iter_mut().zip(&ex.direct) {
            for k in 0..3 {
                t[k] += d[k];
            }
        }
    }
    // Every atom's share of the reciprocal fields, against the density of the whole sweep
    // (the global set, whose chunks come in the order of its points).
    for (prep, weights) in preps.iter().zip(&weighted) {
        if let Some(source) = prep.sources.as_ref().filter(|_| !weights.is_empty()) {
            let sym = sets.iter().find(|s| s.global).and_then(|s| s.sym);
            let fields = solid.es.contracted_fields(grid, source, sym, weights);
            for (t, f) in total.iter_mut().zip(fields) {
                for k in 0..3 {
                    t[k] -= f[k];
                }
            }
        }
    }
    let mut pair_virial = [[R::ZERO; 3]; 3];
    let mut enn = vec![[0.; 3]; atoms];
    for &(state, part) in passes {
        // The rVV10 pair term: the explicit derivative of the double sum over the points.
        if let Some(b) = state.nonlocal_b {
            let sigma: Vec<R> = (0..n)
                .map(|g| {
                    (0..3)
                        .map(|a| state.total_gradient[a][g] * state.total_gradient[a][g])
                        .sum()
                })
                .collect();
            let owner: Vec<usize> = grid.owner.iter().map(|&o| o as usize).collect();
            let centers: Vec<[f64; 3]> = grid.rules.iter().map(|r| r.center).collect();
            let (pair, virial) = super::nonlocal::pair_derivatives(
                &grid.points,
                &solid.weight,
                (&state.adjoint_density, &sigma),
                (b, R::WEIGHT_CUTOFF),
                (&grid.cell, state.nonlocal_reach),
                (&owner, &centers),
            );
            for a in 0..atoms {
                for k in 0..3 {
                    total[a][k] += pair[3 * a + k];
                }
            }
            pair_virial = virial;
        }
        if part == Part::All {
            for (e, v) in enn.iter_mut().zip(nuclear_repulsion_forces(solid, grid)) {
                for k in 0..3 {
                    e[k] += v[k];
                }
            }
            if let Some(solv) = &state.solvation {
                let resolved;
                let solv_ref = if solv.forces_ready {
                    solv
                } else if let Some(ws) = solid.solvation.get() {
                    let nk = solid.kpoints.len();
                    let m = solid.m();
                    let mut density_k: Vec<super::solid::Matrix<R>> = (0..nk)
                        .map(|_| super::solid::Matrix::<R>::zeros(m, m))
                        .collect();
                    for k in 0..nk {
                        let c = &state.coefficients[k];
                        for (i, &f) in state.occupations[k].iter().enumerate() {
                            if f.mag() > R::constant(1e-14) {
                                let ca = c.view((0, i), (m, 1));
                                let cb = c.view((m, i), (m, 1));
                                density_k[k] += (ca * ca.adjoint() + cb * cb.adjoint())
                                    * Complex::new(f, R::ZERO);
                            }
                        }
                    }
                    resolved = ws.evaluate(
                        &solid.ctx,
                        solid,
                        &state.adjoint_density,
                        &density_k,
                        mandacaru_periodic::solvation::REACTION_TOLERANCE,
                    )?;
                    &resolved
                } else {
                    solv
                };
                for (e, nf) in enn.iter_mut().zip(&solv_ref.nuclear_forces) {
                    for k in 0..3 {
                        e[k] += nf[k];
                    }
                }
            }
        }
    }
    // The sums over the irreducible k-points are completed by the group average: the force on
    // atom `g a` is the rotated force on atom `a`, the tensor is rotated both ways.
    let group = solid.symmetry_table().filter(|_| symmetric);
    if let Some(sym) = group {
        let inverse = R::constant(1. / sym.len() as f64);
        let mut mean = vec![[R::ZERO; 3]; atoms];
        for (s, partner) in sym.rotations.iter().zip(&sym.atom) {
            for a in 0..atoms {
                let b = partner[a] as usize;
                for i in 0..3 {
                    for j in 0..3 {
                        mean[b][i] += R::constant(s[i][j]) * total[a][j];
                    }
                }
            }
        }
        for (t, mn) in total.iter_mut().zip(&mean) {
            for k in 0..3 {
                t[k] = mn[k] * inverse;
            }
        }
    }
    let forces = (0..atoms)
        .map(|a| std::array::from_fn(|k| -total[a][k].report() + enn[a][k]))
        .collect();
    if !stress {
        return Ok((forces, None));
    }
    let state = passes[0].0;
    let explicit = if whole {
        solid
            .es
            .virial_at(grid, &state.adjoint_density, &solid.charges, gsym)
    } else {
        [[R::ZERO; 3]; 3]
    };
    let mut exchange_virial = [[R::ZERO; 3]; 3];
    for ex in preps.iter().filter_map(|p| p.exact.as_ref()) {
        for i in 0..3 {
            for j in 0..3 {
                exchange_virial[i][j] += ex.virial[i][j] + ex.direct_virial[i][j];
            }
        }
    }
    let mut partial: [[R; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            vir[i][j] + explicit[i][j] + exchange_virial[i][j] + pair_virial[i][j]
        })
    });
    if let Some(sym) = group {
        let inverse = R::constant(1. / sym.len() as f64);
        let mut mean = [[R::ZERO; 3]; 3];
        for s in &sym.rotations {
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        for l in 0..3 {
                            mean[i][j] += R::constant(s[i][k] * s[j][l]) * partial[k][l];
                        }
                    }
                }
            }
        }
        partial = mean.map(|row| row.map(|v| v * inverse));
    }
    let enn = match explicit_virial {
        None => nuclear_repulsion_virial(solid, grid),
        Some(v) => v,
    };
    let volume = grid.cell.given_volume();
    let solv_virial: [[f64; 3]; 3] = if whole {
        match &state.solvation {
            Some(s) if s.forces_ready => s.continuum_virial,
            Some(_) => solid
                .solvation
                .get()
                .and_then(|ws| ws.last_eval())
                .filter(|e| e.forces_ready)
                .map_or([[0.0; 3]; 3], |e| e.continuum_virial),
            None => [[0.0; 3]; 3],
        }
    } else {
        [[0.0; 3]; 3]
    };
    let raw: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| partial[i][j].report() + enn[i][j] + solv_virial[i][j])
    });
    let raw = grid.cell.periodic_strain(raw);
    let sigma =
        std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (raw[i][j] + raw[j][i]) / volume));
    Ok((forces, Some(sigma)))
}
