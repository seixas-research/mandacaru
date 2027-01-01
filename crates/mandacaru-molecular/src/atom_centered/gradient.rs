//! The nuclear gradient of a converged determinant on the atom-centered grid: the force on each
//! nucleus from the nuclear attraction of the density (Hellmann-Feynman) and from the motion of
//! the orbitals centered on it (the Pulay terms: the one-body and Hartree and exchange-correlation
//! matrices differentiated through the orbitals, and the overlap through the energy-weighted
//! density). The grid is taken as the continuum integral it approximates: the weights of the
//! partition and the motion of the points with their atom cancel in the continuum and are the
//! quadrature error of a gradient.
use super::engine::{column_scaled, Engine};
use super::partition::pair_distances;
use crate::invalid;
use mandacaru_basis::{zora_kernel_slope, Basis};
use mandacaru_math::{gemm::real_product, projection::Series, Result};
use mandacaru_models::grid_xc::{chunked_sum, GridReal};
use nalgebra::DMatrix;
use rayon::prelude::*;

/// Points whose orbital second derivatives are held at once.
const CHUNK: usize = 2048;

/// The exchange-correlation energy and its point fields (`v_rho` per spin, `dE/d grad rho` per
/// spin, and `dE/d tau` per spin) of the spin densities `rho`, density gradients `grho` and kinetic
/// energy densities `tau` (empty unless the functional is a meta-GGA) at the points of `weight`.
pub(super) type XcFields<R> = (R, Vec<Vec<R>>, Vec<[Vec<R>; 3]>, Vec<Vec<R>>, Vec<R>);

pub(crate) fn xc_fields<R: GridReal>(
    functional: &str,
    weight: &[R],
    rho: &[Vec<R>],
    grho: &[[Vec<R>; 3]],
    tau: &[Vec<R>],
) -> Result<XcFields<R>> {
    let kind = mandacaru_models::functional(functional)?.semilocal;
    if kind.meta() && tau.is_empty() {
        return Err(invalid("a meta-GGA needs the kinetic energy density"));
    }
    let gradient = kind.gradient();
    let n = weight.len();
    let spins = rho.len();
    let spin = |s: usize| if spins == 1 { 0 } else { s };
    let mut scalar = vec![vec![R::ZERO; n]; 2];
    let mut vector: Vec<[Vec<R>; 3]> = (0..2)
        .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
        .collect();
    let mut slope = vec![vec![R::ZERO; n]; 2];
    let mut density = vec![R::ZERO; n];
    let eval_chunk = |start: usize,
                      s0: &mut [R],
                      s1: &mut [R],
                      sl0: &mut [R],
                      sl1: &mut [R],
                      v0x: &mut [R],
                      v0y: &mut [R],
                      v0z: &mut [R],
                      v1x: &mut [R],
                      v1y: &mut [R],
                      v1z: &mut [R],
                      dens: &mut [R]|
     -> Result<()> {
        let two = R::constant(2.);
        for i in 0..dens.len() {
            let g = start + i;
            let raw_up = rho[0][g];
            let raw_dn = rho[spin(1)][g];
            // Pulay density mixing on open-shell f/d atoms (e.g. Gd) can produce tiny negative
            // excursions in a minority channel; clamp negative values to zero while preserving
            // NaN (so non-finite bugs still error) and leaving nonnegative points bit-identical.
            let up = if raw_up < R::ZERO { R::ZERO } else { raw_up };
            let dn = if raw_dn < R::ZERO { R::ZERO } else { raw_dn };
            if up + dn <= R::WEIGHT_CUTOFF {
                continue;
            }
            let g0 = if gradient && !(raw_up < R::ZERO) {
                [
                    grho[spin(0)][0][g],
                    grho[spin(0)][1][g],
                    grho[spin(0)][2][g],
                ]
            } else {
                [R::ZERO; 3]
            };
            let g1 = if gradient && !(raw_dn < R::ZERO) {
                [
                    grho[spin(1)][0][g],
                    grho[spin(1)][1][g],
                    grho[spin(1)][2][g],
                ]
            } else {
                [R::ZERO; 3]
            };
            let (uu, ud, dd) = if gradient {
                (
                    g0[0] * g0[0] + g0[1] * g0[1] + g0[2] * g0[2],
                    g0[0] * g1[0] + g0[1] * g1[1] + g0[2] * g1[2],
                    g1[0] * g1[0] + g1[1] * g1[1] + g1[2] * g1[2],
                )
            } else {
                (R::ZERO, R::ZERO, R::ZERO)
            };
            let (tu, td) = if tau.is_empty() {
                (R::ZERO, R::ZERO)
            } else {
                let raw_tu = tau[0][g];
                let raw_td = tau[spin(1)][g];
                (
                    if raw_up < R::ZERO || raw_tu < R::ZERO {
                        R::ZERO
                    } else {
                        raw_tu
                    },
                    if raw_dn < R::ZERO || raw_td < R::ZERO {
                        R::ZERO
                    } else {
                        raw_td
                    },
                )
            };
            let (e, p) = R::point(kind, [up, dn, uu, ud, dd, tu, td], false)?;
            dens[i] = e;
            s0[i] = p[0];
            s1[i] = p[1];
            sl0[i] = p[5];
            sl1[i] = p[6];
            if gradient {
                v0x[i] = two * p[2] * g0[0] + p[3] * g1[0];
                v0y[i] = two * p[2] * g0[1] + p[3] * g1[1];
                v0z[i] = two * p[2] * g0[2] + p[3] * g1[2];
                v1x[i] = two * p[4] * g1[0] + p[3] * g0[0];
                v1y[i] = two * p[4] * g1[1] + p[3] * g0[1];
                v1z[i] = two * p[4] * g1[2] + p[3] * g0[2];
            }
        }
        Ok(())
    };
    {
        let (s0, s1) = scalar.split_at_mut(1);
        let (sl0, sl1) = slope.split_at_mut(1);
        let (v0, v1) = vector.split_at_mut(1);
        let [v0x, v0y, v0z] = &mut v0[0];
        let [v1x, v1y, v1z] = &mut v1[0];
        if n >= 2 * CHUNK {
            s0[0]
                .par_chunks_mut(CHUNK)
                .zip(s1[0].par_chunks_mut(CHUNK))
                .zip(sl0[0].par_chunks_mut(CHUNK))
                .zip(sl1[0].par_chunks_mut(CHUNK))
                .zip(v0x.par_chunks_mut(CHUNK))
                .zip(v0y.par_chunks_mut(CHUNK))
                .zip(v0z.par_chunks_mut(CHUNK))
                .zip(v1x.par_chunks_mut(CHUNK))
                .zip(v1y.par_chunks_mut(CHUNK))
                .zip(v1z.par_chunks_mut(CHUNK))
                .zip(density.par_chunks_mut(CHUNK))
                .enumerate()
                .try_for_each(
                    |(
                        chunk,
                        ((((((((((s0, s1), sl0), sl1), v0x), v0y), v0z), v1x), v1y), v1z), dens),
                    )| {
                        eval_chunk(
                            chunk * CHUNK,
                            s0,
                            s1,
                            sl0,
                            sl1,
                            v0x,
                            v0y,
                            v0z,
                            v1x,
                            v1y,
                            v1z,
                            dens,
                        )
                    },
                )?;
        } else {
            eval_chunk(
                0,
                &mut s0[0],
                &mut s1[0],
                &mut sl0[0],
                &mut sl1[0],
                v0x,
                v0y,
                v0z,
                v1x,
                v1y,
                v1z,
                &mut density,
            )?;
        }
    }
    let mut energy = Series::<R>::new();
    for g in 0..n {
        if density[g] != R::ZERO {
            energy.add(density[g] * weight[g]);
        }
    }
    Ok((energy.value(), scalar, vector, slope, density))
}

/// The slot of the symmetric second derivative `(i, j)` among six.
fn slot(i: usize, j: usize) -> usize {
    let (i, j) = if i <= j { (i, j) } else { (j, i) };
    [[0, 1, 2], [1, 3, 4], [2, 4, 5]][i][j]
}

/// The two parts of the nuclear gradient, `3 * atoms` values each: the force of the density on
/// the nuclei through the bare nuclear attraction (Hellmann-Feynman), and the orbital-motion
/// terms with the overlap term (Pulay). `spins` are the AO spin densities (one for a closed shell,
/// standing for two equal spins) and `energy_weighted` the matching `sum_i f_i e_i c_i c_i^T`.
pub fn gradient<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    functional: Option<&str>,
    spins: &[DMatrix<R>],
    energy_weighted: &[DMatrix<R>],
) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
    gradient_with_field(engine, basis, functional, spins, energy_weighted, None)
}

/// Like [`gradient`], with an optional uniform external electric field `(field_ha_bohr, origin_bohr)`
/// adding `E . (r - origin)` to the external potential and `E` to its spatial gradient.
pub fn gradient_with_field<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    functional: Option<&str>,
    spins: &[DMatrix<R>],
    energy_weighted: &[DMatrix<R>],
    electric_field: Option<([f64; 3], [f64; 3])>,
) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
    gradient_of_terms(
        engine,
        basis,
        functional,
        spins,
        energy_weighted,
        None,
        Part::All,
        None,
        electric_field,
    )
}

/// Which of the energy's terms a pass differentiates.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    /// Kinetic, nuclear attraction, Hartree and exchange-correlation (the mean-field energy).
    All,
    /// The one-electron part only: kinetic energy (scalar-relativistic kernel included) and the
    /// nuclear attraction, with the overlap term of the energy-weighted density.
    OneBody,
    /// The Hartree energy `1/2 (rho|rho)` of the density alone.
    Hartree,
}

/// The one-electron part of the gradient (Hartree per Bohr, three per atom, Hellmann-Feynman and
/// Pulay as [`gradient`]) of the spin densities `spins` and the overlap term of `energy_weighted`.
pub fn one_body_gradient<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    spins: &[DMatrix<R>],
    energy_weighted: &[DMatrix<R>],
) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
    one_body_gradient_with_field(engine, basis, spins, energy_weighted, None)
}

/// Like [`one_body_gradient`], with an optional uniform external electric field
/// `(field_ha_bohr, origin_bohr)`.
pub fn one_body_gradient_with_field<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    spins: &[DMatrix<R>],
    energy_weighted: &[DMatrix<R>],
    electric_field: Option<([f64; 3], [f64; 3])>,
) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
    gradient_of_terms(
        engine,
        basis,
        None,
        spins,
        energy_weighted,
        None,
        Part::OneBody,
        None,
        electric_field,
    )
}

/// The gradient of the Hartree energy `1/2 (rho|rho)` of the density `rho = 2 sum_ab D_ab phi_a
/// phi_b` of `density` (the spin density of a closed shell standing for two equal spins):
/// returns the Pulay and the grid parts, the Hellmann-Feynman part being zero.
pub fn hartree_gradient<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    density: &DMatrix<R>,
) -> Result<(Vec<R>, Vec<R>)> {
    let (_, pulay, grid) = gradient_of_terms(
        engine,
        basis,
        None,
        std::slice::from_ref(density),
        &[],
        None,
        Part::Hartree,
        None,
        None,
    )?;
    Ok((pulay, grid))
}

/// [`hartree_gradient`] of the short-range interaction `erfc(w r) / r` (the kernel of
/// [`Engine::kernel`]): the gradient of `1/2 (rho|rho)_w`; `omega` zero is the Coulomb kernel.
pub fn screened_hartree_gradient<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    density: &DMatrix<R>,
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    let kernel = (omega > 0.).then(|| engine.kernel(omega));
    let (_, pulay, grid) = gradient_of_terms(
        engine,
        basis,
        None,
        std::slice::from_ref(density),
        &[],
        None,
        Part::Hartree,
        kernel.as_deref(),
        None,
    )?;
    Ok((pulay, grid))
}

/// The geometry derivative, at fixed density matrices `spins` (one per spin, so two), of the
/// bilinear form `sum_g w_g [scalar_g rho_g + vector_g . grad rho_g]` of the point fields
/// `scalar` and `vector` (empty for no gradient term) with the densities, plus the weight
/// derivative of the energy per volume `eps` (`sum_g w_g eps_g`): the three parts of
/// [`gradient`] (Hellmann-Feynman zero). The excited-state gradient's exchange-correlation terms
/// are passes of this with the fields of the ground state and of its first and second change.
pub fn field_gradient<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    spins: &[DMatrix<R>],
    scalar: &[R],
    vector: &[Vec<R>; 3],
    kinetic: &[R],
    eps: &[R],
) -> Result<(Vec<R>, Vec<R>)> {
    let terms = Terms {
        weight_derivative: eps.to_vec(),
        scalar: scalar.to_vec(),
        vector: vector.clone(),
        kinetic: kinetic.to_vec(),
    };
    let (_, pulay, grid) = gradient_of_terms(
        engine,
        basis,
        None,
        spins,
        &[],
        Some(&terms),
        Part::All,
        None,
        None,
    )?;
    Ok((pulay, grid))
}

/// The point fields of a nonlocal term that is the whole energy of a gradient pass: its energy per
/// unit weight of each point, and its density and gradient fields (per spin channel).
struct Terms<R> {
    weight_derivative: Vec<R>,
    scalar: Vec<R>,
    vector: [Vec<R>; 3],
    /// The slope `dE/d tau` of a meta-GGA term (empty for none).
    kinetic: Vec<R>,
}

fn gradient_of_terms<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    functional: Option<&str>,
    spins: &[DMatrix<R>],
    energy_weighted: &[DMatrix<R>],
    only: Option<&Terms<R>>,
    part: Part,
    screened: Option<&super::screened::Screened<R>>,
    electric_field: Option<([f64; 3], [f64; 3])>,
) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
    // A pass over a field-only term has no kinetic energy, nuclear attraction or Hartree term.
    let kinetic = if only.is_some() || part == Part::Hartree {
        R::ZERO
    } else {
        R::ONE
    };
    // The atomic ZORA kernel of a scalar-relativistic basis scales the kinetic energy point by point.
    let relativistic = only.is_none() && part != Part::Hartree && !engine.kernel.is_empty();
    let kernel_at = |point: usize| -> R {
        if relativistic {
            engine.kernel[point]
        } else {
            kinetic
        }
    };
    let restricted = spins.len() == 1;
    let multiplicity = if restricted { R::constant(2.) } else { R::ONE };
    let n = engine.grid.len();
    let m = engine.m();
    let atoms = engine.grid.centers.len();
    let mut total = spins[0].clone();
    for d in &spins[1..] {
        total += d;
    }
    if restricted {
        total *= R::constant(2.);
    }
    // The fields on the whole grid (computing `AtomFields` and `v_h` from one `solve_radial`).
    let (rho_total, hartree, external, fields) = if only.is_some() {
        (vec![R::ZERO; n], vec![R::ZERO; n], vec![R::ZERO; n], None)
    } else {
        let rho_total = engine.density(&total);
        let (hartree, fields) = if part == Part::OneBody {
            (vec![R::ZERO; n], None)
        } else {
            let (fields, v_h) = super::hartree::AtomFields::new_with_potential(
                &engine.grid,
                engine.lmax,
                &rho_total,
                screened,
            )?;
            let u = super::hartree::adjoint_potential_with(
                &engine.grid,
                engine.lmax,
                &rho_total,
                screened,
            )?;
            let half = R::constant(0.5);
            let mean: Vec<R> = v_h.iter().zip(&u).map(|(v, u)| half * (*v + *u)).collect();
            (mean, Some(fields))
        };
        let mut external = if part == Part::Hartree {
            vec![R::ZERO; n]
        } else {
            engine.nuclear_potential()
        };
        if part != Part::Hartree {
            if let Some((ef, origin)) = electric_field {
                for (g, v) in external.iter_mut().enumerate() {
                    let p = engine.grid.points[g];
                    let shift = ef[0] * (p[0] - origin[0])
                        + ef[1] * (p[1] - origin[1])
                        + ef[2] * (p[2] - origin[2]);
                    *v += R::constant(shift);
                }
            }
        }
        (rho_total, hartree, external, fields)
    };
    let weights = &engine.grid.weight;
    // A state invariant under the point group of the grid sweeps the orbit representatives with
    // their orbit weights; the per-atom sums are then averaged over the group (below).
    let wedge = if only.is_none()
        && part == Part::All
        && functional.is_some()
        && electric_field.is_none()
    {
        engine.symmetric_wedge_force(spins, energy_weighted)
    } else {
        None
    };
    let points: Vec<usize> = match wedge {
        Some(w) => w.rep.clone(),
        None => (0..n).collect(),
    };
    let np = points.len();
    let phi_sweep = wedge.map_or(&engine.phi, |w| &w.phi);
    let dphi_sweep = wedge.map_or(&engine.dphi, |w| &w.dphi);
    // The energy weight of each point of the sweep, at the grid index of the point.
    let sweep_weight: Vec<R> = match wedge {
        Some(w) => {
            let mut v = vec![R::ZERO; n];
            for (q, &p) in w.rep.iter().enumerate() {
                v[p] = w.orbit_weight[q];
            }
            v
        }
        None => vec![],
    };
    let sweep = |p: usize| -> R {
        if wedge.is_some() {
            sweep_weight[p]
        } else {
            weights[p]
        }
    };
    let channels: Vec<DMatrix<R>> = spins.iter().map(|d| real_product(d, phi_sweep)).collect();
    let spin_density: Vec<Vec<R>> = channels
        .iter()
        .map(|c| {
            (0..np)
                .map(|g| c.column(g).dot(&phi_sweep.column(g)))
                .collect()
        })
        .collect();
    let (scalar, vector, slope, eps): (Vec<Vec<R>>, Vec<[Vec<R>; 3]>, Vec<Vec<R>>, Vec<R>) =
        match (functional, only) {
            (_, Some(t)) => (
                vec![t.scalar.clone(); 2],
                (0..2).map(|_| t.vector.clone()).collect(),
                if t.kinetic.is_empty() {
                    vec![vec![R::ZERO; n]; 2]
                } else {
                    vec![t.kinetic.clone(); 2]
                },
                t.weight_derivative.clone(),
            ),
            (functional, None) => match functional {
                Some(name) => {
                    let kind = mandacaru_models::functional(name)?.semilocal;
                    let grho: Vec<[Vec<R>; 3]> = if kind.gradient() {
                        channels
                            .iter()
                            .map(|c| {
                                std::array::from_fn(|a| {
                                    (0..np)
                                        .map(|g| {
                                            R::constant(2.)
                                                * c.column(g).dot(&dphi_sweep[a].column(g))
                                        })
                                        .collect()
                                })
                            })
                            .collect()
                    } else {
                        vec![]
                    };
                    let tau: Vec<Vec<R>> = if kind.meta() {
                        match wedge {
                            None => spins.iter().map(|d| engine.kinetic_density(d)).collect(),
                            Some(_) => spins
                                .iter()
                                .map(|d| {
                                    let cd: Vec<DMatrix<R>> =
                                        (0..3).map(|i| real_product(d, &dphi_sweep[i])).collect();
                                    (0..np)
                                        .map(|g| {
                                            (0..3)
                                                .map(|i| {
                                                    R::constant(0.5)
                                                        * dphi_sweep[i]
                                                            .column(g)
                                                            .dot(&cd[i].column(g))
                                                })
                                                .sum()
                                        })
                                        .collect()
                                })
                                .collect(),
                        }
                    } else {
                        vec![]
                    };
                    match wedge {
                        None => {
                            let (_, scalar, vector, slope, eps) =
                                xc_fields(name, weights, &spin_density, &grho, &tau)?;
                            (scalar, vector, slope, eps)
                        }
                        Some(w) => {
                            // The fields at the representatives, placed at their grid indices
                            // (the other points are never read).
                            let (_, on_scalar, on_vector, on_slope, on_eps) =
                                xc_fields(name, &w.orbit_weight, &spin_density, &grho, &tau)?;
                            let place = |values: &[R]| -> Vec<R> {
                                let mut full = vec![R::ZERO; n];
                                for (q, &p) in w.rep.iter().enumerate() {
                                    full[p] = values[q];
                                }
                                full
                            };
                            (
                                on_scalar.iter().map(|v| place(v)).collect(),
                                on_vector
                                    .iter()
                                    .map(|v| std::array::from_fn(|a| place(&v[a])))
                                    .collect(),
                                on_slope.iter().map(|v| place(v)).collect(),
                                place(&on_eps),
                            )
                        }
                    }
                }
                None => (
                    vec![vec![R::ZERO; n]; 2],
                    (0..2)
                        .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
                        .collect(),
                    vec![vec![R::ZERO; n]; 2],
                    vec![R::ZERO; n],
                ),
            },
        };
    // A point moves with its owner atom, so the terms of the owner's own nucleus, functions,
    // kernel and field cancel exactly between the two derivative accumulators. float32 drops them:
    // each is huge near a heavy nucleus and their rounding would be the force. float64 keeps both
    // sums.
    let cancel_own = std::mem::size_of::<R>() == 4;
    let mut owners = vec![0usize; n];
    for (ia, atom) in engine.grid.atoms.iter().enumerate() {
        let end = (atom.first + atom.radial.len() * atom.angular).min(n);
        owners[atom.first..end].fill(ia);
    }
    let owner_of = |g: usize| -> usize { owners[g] };
    // Hellmann-Feynman: the density against the derivative of -Z/|r - R| with respect to R.
    let hellmann_feynman: Vec<R> = if part == Part::Hartree {
        vec![R::ZERO; 3 * atoms]
    } else {
        (0..atoms)
            .into_par_iter()
            .flat_map_iter(|b| {
                let center = engine.grid.centers[b];
                let z = engine.charges[b];
                let mut acc = [R::ZERO; 3];
                for k in 0..3 {
                    acc[k] = chunked_sum((0..n).map(|g| {
                        if cancel_own && owners[g] == b {
                            return R::ZERO;
                        }
                        let p = engine.grid.points[g];
                        let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                        let r3 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).powf(1.5);
                        -R::constant(z * d[k] / r3) * rho_total[g] * weights[g]
                    }));
                }
                acc
            })
            .collect()
    };
    // `fields` was already built above from the single `solve_radial` call.
    let c_total = real_product(&total, phi_sweep);
    // The orbital-motion terms by blocks of points.
    // Sums over every point of the grid: compensated in float32 ([`Series`]), where the plain
    // running sum left the forces 2e-4 Ha/Bohr apart next to a heavy atom; the plain `+=` in
    // float64.
    let mut moving = vec![[Series::<R>::new(); 3]; m];
    let mut overlap = vec![[Series::<R>::new(); 3]; m];
    let mut grid_term = vec![Series::<R>::new(); 3 * atoms];
    let distances = pair_distances(&engine.grid.centers);
    let mut w_scratch = super::partition::WeightScratch::new(&distances);
    let half = R::constant(0.5);
    let mut first = 0;
    while first < np {
        let count = CHUNK.min(np - first);
        let phi = phi_sweep.columns(first, count).into_owned();
        let dphi: Vec<DMatrix<R>> = (0..3)
            .map(|a| dphi_sweep[a].columns(first, count).into_owned())
            .collect();
        let hessian_rows: Vec<Vec<[R; 6]>> = (first..first + count)
            .into_par_iter()
            .map(|g| {
                let point = engine.grid.points[points[g]].map(R::constant);
                basis
                    .orbitals
                    .iter()
                    .map(|orbital| {
                        let (_, h) = orbital.derivatives_in(point).ok_or_else(|| {
                            invalid(
                                "the second derivatives of this basis function are not available",
                            )
                        })?;
                        Ok([h[0][0], h[0][1], h[0][2], h[1][1], h[1][2], h[2][2]])
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut hessian: Vec<DMatrix<R>> = (0..6).map(|_| DMatrix::<R>::zeros(m, count)).collect();
        for (g, row) in hessian_rows.iter().enumerate() {
            for (a, h) in row.iter().enumerate() {
                for s in 0..6 {
                    hessian[s][(a, g)] = h[s];
                }
            }
        }
        // The energy-weighted density against the orbitals.
        let mut w_phi = DMatrix::<R>::zeros(m, count);
        for w in energy_weighted {
            w_phi += real_product(w, &phi) * multiplicity;
        }
        // The integrand of the energy at each point and its gradient (the grid moves with its atom
        // and its weights follow the partition).
        let mut f_value = vec![R::ZERO; count];
        let mut f_grad = vec![[R::ZERO; 3]; count];
        // Each atom's potential gradient at the points and the kinetic density it multiplies.
        let atom_slopes: Vec<Vec<[f64; 3]>> = if relativistic {
            (0..count)
                .map(|g| engine.zora_gradients(points[first + g]))
                .collect()
        } else {
            vec![]
        };
        let mut kinetic_sum = vec![R::ZERO; count];
        for (s, d) in spins.iter().enumerate() {
            let c = real_product(d, &phi);
            let cd: Vec<DMatrix<R>> = (0..3).map(|i| real_product(d, &dphi[i])).collect();
            let vec_s = &vector[s];
            for g in 0..count {
                let point = points[first + g];
                let owner = owner_of(point);
                let own = |atom: usize| cancel_own && atom == owner;
                let u = external[point] + hartree[point] + scalar[s][point];
                let w = sweep(point) * multiplicity;
                let v: [R; 3] = if vec_s[0].is_empty() {
                    [R::ZERO; 3]
                } else {
                    [vec_s[0][point], vec_s[1][point], vec_s[2][point]]
                };
                let vt = slope[s][point];
                let kg = kernel_at(point);
                {
                    let (mut rho_s, mut tau_s) = (R::ZERO, R::ZERO);
                    let mut gtau = [R::ZERO; 3];
                    let mut grho = [R::ZERO; 3];
                    let mut hrho = [[R::ZERO; 3]; 3];
                    for a in 0..m {
                        let ca = c[(a, g)];
                        rho_s += phi[(a, g)] * ca;
                        for k in 0..3 {
                            let dk = dphi[k][(a, g)];
                            let cdk = cd[k][(a, g)];
                            tau_s += half * dk * cdk;
                            grho[k] += R::constant(2.) * dk * ca;
                            for i in 0..3 {
                                let h = hessian[slot(k, i)][(a, g)];
                                gtau[k] += h * cd[i][(a, g)];
                                hrho[k][i] += R::constant(2.) * (h * ca + dphi[i][(a, g)] * cdk);
                            }
                        }
                    }
                    let vn = external[point];
                    let point_xyz = engine.grid.points[point];
                    let mut gvn = [0.; 3];
                    for (b, (center, &z)) in
                        engine.grid.centers.iter().zip(&engine.charges).enumerate()
                    {
                        if own(b) {
                            continue;
                        }
                        let dv: [f64; 3] = std::array::from_fn(|k| point_xyz[k] - center[k]);
                        let r3 = dv.iter().map(|x| x * x).sum::<f64>().powf(1.5);
                        for k in 0..3 {
                            gvn[k] += z * dv[k] / r3;
                        }
                    }
                    if let Some((ef, _)) = electric_field {
                        for k in 0..3 {
                            gvn[k] += ef[k];
                        }
                    }
                    f_value[g] += multiplicity * (kg * tau_s + vn * rho_s);
                    kinetic_sum[g] += multiplicity * tau_s;
                    for k in 0..3 {
                        // float32 takes the orbitals' part from the other atoms' functions, in
                        // the loop below.
                        let mut t = if cancel_own {
                            rho_s * kinetic * R::constant(gvn[k])
                        } else {
                            gtau[k] * (kg + vt)
                                + (vn + scalar[s][point]) * grho[k]
                                + rho_s * kinetic * R::constant(gvn[k])
                        };
                        if !cancel_own {
                            for i in 0..3 {
                                t += v[i] * hrho[k][i];
                            }
                        }
                        if relativistic {
                            // The point moves through the kernel: grad k = k^2/(2c^2) sum_b grad V_b.
                            let slope_k = zora_kernel_slope(kg.report());
                            let sum: f64 = atom_slopes[g]
                                .iter()
                                .enumerate()
                                .filter(|(b, _)| !own(*b))
                                .map(|(_, d)| d[k])
                                .sum();
                            t += tau_s * R::constant(slope_k * sum);
                        }
                        f_grad[g][k] += multiplicity * t;
                    }
                }
                for a in 0..m {
                    if own(basis.orbitals[a].atom) {
                        continue;
                    }
                    let ca = c[(a, g)];
                    let cda = [cd[0][(a, g)], cd[1][(a, g)], cd[2][(a, g)]];
                    let first_part = u * ca + v[0] * cda[0] + v[1] * cda[1] + v[2] * cda[2];
                    for k in 0..3 {
                        let mut sum = dphi[k][(a, g)] * first_part;
                        for i in 0..3 {
                            sum += hessian[slot(k, i)][(a, g)]
                                * (v[i] * ca + half * (kg + vt) * cda[i]);
                        }
                        moving[a][k].add(w * sum);
                        if cancel_own {
                            f_grad[g][k] += multiplicity * R::constant(2.) * sum;
                        }
                    }
                }
            }
        }
        // Every atom's Hartree field at the points of the block (`[point * stride + atom]`).
        let stride = if fields.is_some() { atoms } else { 0 };
        let mut block_fields = vec![[R::ZERO; 3]; count * stride];
        if let Some(fields) = &fields {
            block_fields
                .par_chunks_mut(stride)
                .enumerate()
                .for_each_init(
                    || fields.scratch(),
                    |scratch, (g, row)| {
                        for (b, field) in row.iter_mut().enumerate() {
                            *field = fields.gradient(&engine.grid, b, points[first + g], scratch);
                        }
                    },
                );
        }
        for g in 0..count {
            let w = sweep(points[first + g]);
            let (mut rho_w, mut grad_w) = (R::ZERO, [R::ZERO; 3]);
            let owner = owner_of(points[first + g]);
            let own = |atom: usize| cancel_own && atom == owner;
            for a in 0..m {
                rho_w += phi[(a, g)] * w_phi[(a, g)];
                if own(basis.orbitals[a].atom) {
                    continue;
                }
                for k in 0..3 {
                    overlap[a][k].add(w * dphi[k][(a, g)] * w_phi[(a, g)]);
                    grad_w[k] += R::constant(2.) * dphi[k][(a, g)] * w_phi[(a, g)];
                }
            }
            let p = points[first + g];
            let cell = engine.grid.cell[p];
            f_value[g] += eps[p] - rho_w + rho_total[p] * hartree[p];
            let mut grad_rho = [R::ZERO; 3];
            for a in 0..m {
                for k in 0..3 {
                    grad_rho[k] +=
                        R::constant(2.) * dphi_sweep[k][(a, first + g)] * c_total[(a, first + g)];
                }
            }
            for k in 0..3 {
                let mut field = R::ZERO;
                let at_point = &block_fields[g * stride..(g + 1) * stride];
                for (b, atom_field) in at_point.iter().enumerate() {
                    if !own(b) {
                        field += atom_field[k];
                    }
                }
                // (The Hartree potential's part of the orbitals is in the float32 loop above.)
                f_grad[g][k] += if cancel_own {
                    R::constant(0.5) * rho_total[p] * field
                } else {
                    hartree[p] * grad_rho[k] + R::constant(0.5) * rho_total[p] * field
                };
                for (b, atom_field) in at_point.iter().enumerate() {
                    if !own(b) {
                        grid_term[3 * b + k]
                            .add(-(R::constant(0.5) * w * rho_total[p] * atom_field[k]));
                    }
                }
            }
            for k in 0..3 {
                f_grad[g][k] -= grad_w[k];
            }
            if relativistic {
                // The kernel follows each atom: dk/dR_b = -k^2/(2c^2) grad V_b.
                let slope_k = zora_kernel_slope(engine.kernel[p].report());
                for (b, d) in atom_slopes[g].iter().enumerate().filter(|(b, _)| !own(*b)) {
                    for k in 0..3 {
                        grid_term[3 * b + k]
                            .add(-(w * kinetic_sum[g] * R::constant(slope_k * d[k])));
                    }
                }
            }
            if cell >= R::TINY
                && super::partition::weight_derivatives_into(
                    &engine.grid.centers,
                    &distances,
                    engine.grid.points[p],
                    owner,
                    Some(owner),
                    &mut w_scratch,
                )
            {
                let w0 = if wedge.is_some() {
                    w / cell
                } else {
                    engine.grid.weight_over_cell(p)
                };
                for (b, d) in w_scratch.values().iter().enumerate() {
                    for k in 0..3 {
                        grid_term[3 * b + k].add(w0 * R::constant(d[k]) * f_value[g]);
                    }
                }
            }
            for k in 0..3 {
                grid_term[3 * owner + k].add(w * f_grad[g][k]);
            }
        }
        first += count;
    }
    let mut pulay = vec![R::ZERO; 3 * atoms];
    for (a, orbital) in basis.orbitals.iter().enumerate() {
        for k in 0..3 {
            pulay[3 * orbital.atom + k] +=
                R::constant(2.) * (overlap[a][k].value() - moving[a][k].value());
        }
    }
    let mut grid_term: Vec<R> = grid_term.iter().map(Series::value).collect();
    if let Some(wedge) = wedge {
        engine.average_over_group(wedge, &mut pulay);
        engine.average_over_group(wedge, &mut grid_term);
    }
    Ok((hellmann_feynman, pulay, grid_term))
}

impl<R: GridReal> Engine<R> {
    /// The kinetic energy density `1/2 sum_ab D_ab grad phi_a . grad phi_b` of a density matrix
    /// at the points.
    pub fn kinetic_density(&self, d: &DMatrix<R>) -> Vec<R> {
        let n = self.grid.len();
        let mut tau = vec![R::ZERO; n];
        for a in 0..3 {
            let c = real_product(d, &self.dphi[a]);
            for (g, t) in tau.iter_mut().enumerate() {
                *t += R::constant(0.5) * c.column(g).dot(&self.dphi[a].column(g));
            }
        }
        tau
    }
}

impl<R: GridReal> Engine<R> {
    /// The exchange-correlation energy and the potential matrices of the spin densities `d`
    /// (one matrix for a closed shell, two for the spin-polarized case): LDA, GGA and meta-GGA.
    pub fn exchange_correlation(
        &self,
        functional: &str,
        d: &[DMatrix<R>],
    ) -> Result<(R, Vec<DMatrix<R>>)> {
        let (energy, real, _) = self.exchange_correlation_current(functional, d, &[])?;
        Ok((energy, real))
    }

    /// [`Self::exchange_correlation`] with the imaginary parts `imaginary` of complex spin
    /// densities (empty for real ones): a meta-GGA then sees the gauge-invariant kinetic density
    /// Combined Coulomb + exchange-correlation evaluation for molecular SCF: evaluates spin
    /// densities once (avoiding redundant `D * phi` GEMM in `coulomb` + `xc`) and fuses
    /// `v_H + v_xc` into a single local-potential matrix projection per spin channel.
    #[allow(clippy::type_complexity)]
    pub(crate) fn coulomb_and_xc_current(
        &self,
        functional: &str,
        d: &[DMatrix<R>],
        imaginary: &[DMatrix<R>],
    ) -> Result<(R, R, Vec<DMatrix<R>>, Vec<DMatrix<R>>)> {
        let kind = mandacaru_models::functional(functional)?.semilocal;
        let gradient = kind.gradient();
        let n = self.grid.len();
        let spins = d.len();
        if spins == 0 || spins > 2 {
            return Err(invalid("one or two spin densities"));
        }
        let restricted = spins == 1;
        // Delegate to the wedge-specialized path when point-group symmetry is active and valid.
        if imaginary.is_empty() && self.symmetric_wedge_spins(d).is_some() {
            let total = if restricted {
                &d[0] * R::constant(2.)
            } else {
                &d[0] + &d[1]
            };
            let (e_h, j_mat) = self.coulomb(&total)?;
            let (e_xc, mut v_xc, current) =
                self.exchange_correlation_current(functional, d, imaginary)?;
            for v in &mut v_xc {
                *v += &j_mat;
            }
            return Ok((e_h, e_xc, v_xc, current));
        }
        let c: Vec<DMatrix<R>> = d.iter().map(|d| real_product(d, &self.phi)).collect();
        let rho: Vec<Vec<R>> = c
            .iter()
            .map(|c| {
                (0..n)
                    .map(|g| c.column(g).dot(&self.phi.column(g)))
                    .collect()
            })
            .collect();
        let rho_total: Vec<R> = if restricted {
            let two = R::constant(2.);
            rho[0].iter().map(|&r| two * r).collect()
        } else {
            rho[0].iter().zip(&rho[1]).map(|(&a, &b)| a + b).collect()
        };
        let (v_h, v_h_mean) = self.hartree_symmetric(&rho_total)?;
        let e_h = mandacaru_math::projection::long_sum(
            rho_total
                .iter()
                .zip(&v_h)
                .zip(&self.grid.weight)
                .map(|((r, v), w)| *r * *v * *w),
        ) * R::constant(0.5);
        let grho: Vec<[Vec<R>; 3]> = if gradient {
            c.iter()
                .map(|c| {
                    std::array::from_fn(|a| {
                        (0..n)
                            .map(|g| R::constant(2.) * c.column(g).dot(&self.dphi[a].column(g)))
                            .collect()
                    })
                })
                .collect()
        } else {
            vec![]
        };
        let mut tau: Vec<Vec<R>> = if kind.meta() {
            d.iter().map(|d| self.kinetic_density(d)).collect()
        } else {
            vec![]
        };
        let current: Vec<[Vec<R>; 3]> = if kind.meta() && !imaginary.is_empty() {
            imaginary
                .iter()
                .map(|im| {
                    let u = real_product(im, &self.phi);
                    std::array::from_fn(|a| {
                        (0..n)
                            .map(|g| u.column(g).dot(&self.dphi[a].column(g)))
                            .collect()
                    })
                })
                .collect()
        } else {
            vec![]
        };
        for (s, j) in current.iter().enumerate() {
            for g in 0..n {
                let density = rho[s][g];
                if density > R::ZERO {
                    let j2: R = (0..3).map(|a| j[a][g] * j[a][g]).sum();
                    let moved = tau[s][g] - R::constant(0.5) * j2 / density;
                    tau[s][g] = if moved > R::ZERO { moved } else { R::ZERO };
                }
            }
        }
        let (e_xc, mut scalar, vector, slope, _) =
            xc_fields(functional, &self.grid.weight, &rho, &grho, &tau)?;
        let mut current_weights: Vec<[Vec<R>; 3]> = vec![];
        for (s, j) in current.iter().enumerate() {
            let mut weights: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
            for g in 0..n {
                let density = rho[s][g];
                if density > R::ZERO {
                    let v = slope[s][g];
                    let j2: R = (0..3).map(|a| j[a][g] * j[a][g]).sum();
                    scalar[s][g] += R::constant(0.5) * v * j2 / (density * density);
                    for a in 0..3 {
                        weights[a][g] = R::constant(0.5) * v / density * j[a][g];
                    }
                }
            }
            current_weights.push(weights);
        }
        let weighted = |f: &[R]| -> Vec<R> {
            f.iter()
                .zip(&self.grid.weight)
                .map(|(v, w)| *v * *w)
                .collect()
        };
        let mut out = vec![];
        for s in 0..spins {
            // Fuse Hartree and local XC potentials into a single `matrix_of` GEMM.
            for g in 0..n {
                scalar[s][g] += v_h_mean[g];
            }
            let mut f = self.matrix_of(&scalar[s]);
            if gradient {
                for a in 0..3 {
                    let part = real_product(
                        &column_scaled(&self.phi, &weighted(&vector[s][a])),
                        &self.dphi[a].transpose(),
                    );
                    f += &part + part.transpose();
                }
            }
            if kind.meta() {
                let factor: Vec<R> = weighted(&slope[s])
                    .iter()
                    .map(|v| *v * R::constant(0.5))
                    .collect();
                for a in 0..3 {
                    f += real_product(
                        &column_scaled(&self.dphi[a], &factor),
                        &self.dphi[a].transpose(),
                    );
                }
            }
            out.push(f);
        }
        let mut imaginary_out = vec![];
        for weights in &current_weights {
            let mut p = DMatrix::<R>::zeros(self.m(), self.m());
            for a in 0..3 {
                p += real_product(
                    &column_scaled(&self.phi, &weighted(&weights[a])),
                    &self.dphi[a].transpose(),
                );
            }
            imaginary_out.push(&p - p.transpose());
        }
        Ok((e_h, e_xc, out, imaginary_out))
    }

    /// `tau - |j|^2 / (2 n)` of the paramagnetic current `j = sum_ab Im(D_ba) phi_a grad phi_b`,
    /// and returns, beside the real potential matrices, the real antisymmetric matrices `C` whose
    /// `i C` is the current's imaginary part of the Fock matrix (as in the uniform-grid builder;
    /// a uniform vector potential cancels from the kinetic density of an all-electron system).
    #[allow(clippy::type_complexity)]
    pub fn exchange_correlation_current(
        &self,
        functional: &str,
        d: &[DMatrix<R>],
        imaginary: &[DMatrix<R>],
    ) -> Result<(R, Vec<DMatrix<R>>, Vec<DMatrix<R>>)> {
        let kind = mandacaru_models::functional(functional)?.semilocal;
        let gradient = kind.gradient();
        let n = self.grid.len();
        let spins = d.len();
        if spins == 0 || spins > 2 {
            return Err(invalid("one or two spin densities"));
        }
        if imaginary.is_empty() {
            if let Some((wedge, flips)) = self.symmetric_wedge_spins(d) {
                let (energy, v) = self.exchange_correlation_in(wedge, &flips, functional, d)?;
                return Ok((energy, v, vec![]));
            }
        }
        let c: Vec<DMatrix<R>> = d.iter().map(|d| real_product(d, &self.phi)).collect();
        let rho: Vec<Vec<R>> = c
            .iter()
            .map(|c| {
                (0..n)
                    .map(|g| c.column(g).dot(&self.phi.column(g)))
                    .collect()
            })
            .collect();
        // grad rho_s = 2 sum_a C_a g grad phi_a g
        let grho: Vec<[Vec<R>; 3]> = if gradient {
            c.iter()
                .map(|c| {
                    std::array::from_fn(|a| {
                        (0..n)
                            .map(|g| R::constant(2.) * c.column(g).dot(&self.dphi[a].column(g)))
                            .collect()
                    })
                })
                .collect()
        } else {
            vec![]
        };
        let mut tau: Vec<Vec<R>> = if kind.meta() {
            d.iter().map(|d| self.kinetic_density(d)).collect()
        } else {
            vec![]
        };
        // The paramagnetic current of each spin channel and the gauge-invariant kinetic density.
        let current: Vec<[Vec<R>; 3]> = if kind.meta() && !imaginary.is_empty() {
            imaginary
                .iter()
                .map(|im| {
                    let u = real_product(im, &self.phi);
                    std::array::from_fn(|a| {
                        (0..n)
                            .map(|g| u.column(g).dot(&self.dphi[a].column(g)))
                            .collect()
                    })
                })
                .collect()
        } else {
            vec![]
        };
        for (s, j) in current.iter().enumerate() {
            for g in 0..n {
                let density = rho[s][g];
                if density > R::ZERO {
                    let j2: R = (0..3).map(|a| j[a][g] * j[a][g]).sum();
                    let moved = tau[s][g] - R::constant(0.5) * j2 / density;
                    tau[s][g] = if moved > R::ZERO { moved } else { R::ZERO };
                }
            }
        }
        let (energy, mut scalar, vector, slope, _) =
            xc_fields(functional, &self.grid.weight, &rho, &grho, &tau)?;
        // The current's local potential `v_tau |j|^2 / (2 n^2)` and its Fock weights
        // `(v_tau / 2 n) j`.
        let mut current_weights: Vec<[Vec<R>; 3]> = vec![];
        for (s, j) in current.iter().enumerate() {
            let mut weights: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
            for g in 0..n {
                let density = rho[s][g];
                if density > R::ZERO {
                    let v = slope[s][g];
                    let j2: R = (0..3).map(|a| j[a][g] * j[a][g]).sum();
                    scalar[s][g] += R::constant(0.5) * v * j2 / (density * density);
                    for a in 0..3 {
                        weights[a][g] = R::constant(0.5) * v / density * j[a][g];
                    }
                }
            }
            current_weights.push(weights);
        }
        let weighted = |f: &[R]| -> Vec<R> {
            f.iter()
                .zip(&self.grid.weight)
                .map(|(v, w)| *v * *w)
                .collect()
        };
        let mut out = vec![];
        for s in 0..spins {
            let mut f = self.matrix_of(&scalar[s]);
            if gradient {
                for a in 0..3 {
                    let part = real_product(
                        &column_scaled(&self.phi, &weighted(&vector[s][a])),
                        &self.dphi[a].transpose(),
                    );
                    f += &part + part.transpose();
                }
            }
            if kind.meta() {
                let factor: Vec<R> = weighted(&slope[s])
                    .iter()
                    .map(|v| *v * R::constant(0.5))
                    .collect();
                for a in 0..3 {
                    f += real_product(
                        &column_scaled(&self.dphi[a], &factor),
                        &self.dphi[a].transpose(),
                    );
                }
            }
            out.push(f);
        }
        let mut imaginary_out = vec![];
        for weights in &current_weights {
            let mut p = DMatrix::<R>::zeros(self.m(), self.m());
            for a in 0..3 {
                p += real_product(
                    &column_scaled(&self.phi, &weighted(&weights[a])),
                    &self.dphi[a].transpose(),
                );
            }
            imaginary_out.push(&p - p.transpose());
        }
        Ok((energy, out, imaginary_out))
    }
}

impl<R: GridReal> Engine<R> {
    /// The rVV10 nonlocal correlation of the spin densities `d` (one matrix standing for two equal
    /// spins, or two) summed over this engine's points: its energy and the potential matrices
    /// (`dE/dn` as a local potential, `2 dE/dsigma grad n` as a gradient one).
    pub fn nonlocal_correlation(&self, b: f64, d: &[DMatrix<R>]) -> Result<(R, Vec<DMatrix<R>>)> {
        let n = self.grid.len();
        let (terms, _, gradient, _) = self.nonlocal_terms(b, d);
        let mut f = self.matrix_of(&terms.density);
        for a in 0..3 {
            let vector: Vec<R> = (0..n)
                .map(|g| R::constant(2.) * terms.sigma[g] * gradient[a][g] * self.grid.weight[g])
                .collect();
            let part = real_product(
                &column_scaled(&self.phi, &vector),
                &self.dphi[a].transpose(),
            );
            f += &part + part.transpose();
        }
        Ok((terms.energy, vec![f; d.len()]))
    }

    /// The nonlocal terms at the points, with the total density, its gradient and `sigma`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn nonlocal_terms(
        &self,
        b: f64,
        d: &[DMatrix<R>],
    ) -> (super::nonlocal::Nonlocal<R>, Vec<R>, [Vec<R>; 3], Vec<R>) {
        let n = self.grid.len();
        let c: Vec<DMatrix<R>> = d.iter().map(|d| real_product(d, &self.phi)).collect();
        let copies = R::constant(if d.len() == 1 { 2. } else { 1. });
        let total: Vec<R> = (0..n)
            .map(|g| {
                copies
                    * c.iter()
                        .map(|c| c.column(g).dot(&self.phi.column(g)))
                        .sum::<R>()
            })
            .collect();
        let gradient: [Vec<R>; 3] = std::array::from_fn(|a| {
            (0..n)
                .map(|g| {
                    copies
                        * c.iter()
                            .map(|c| R::constant(2.) * c.column(g).dot(&self.dphi[a].column(g)))
                            .sum::<R>()
                })
                .collect()
        });
        let sigma: Vec<R> = (0..n)
            .map(|g| (0..3).map(|a| gradient[a][g] * gradient[a][g]).sum())
            .collect();
        let terms = super::nonlocal::evaluate(
            &self.grid.points,
            &self.grid.weight,
            &total,
            &sigma,
            b,
            R::WEIGHT_CUTOFF,
        );
        (terms, total, gradient, sigma)
    }
}

/// The nuclear gradient of the rVV10 nonlocal correlation on the points of `engine` (the rule the
/// pair sum runs on): its orbital-motion (Pulay) terms, and its grid terms (the motion of the
/// points with their atoms, the partition weights and the kernel's dependence on the distance
/// between two points), `3 * atoms` values each, for the AO spin densities `spins`.
pub fn nonlocal_gradient<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    b: f64,
    spins: &[DMatrix<R>],
) -> Result<(Vec<R>, Vec<R>)> {
    let (terms, total, gradient, sigma) = engine.nonlocal_terms(b, spins);
    let n = engine.grid.len();
    let atoms = engine.grid.centers.len();
    let vector: [Vec<R>; 3] = std::array::from_fn(|a| {
        (0..n)
            .map(|g| R::constant(2.) * terms.sigma[g] * gradient[a][g])
            .collect()
    });
    let mut owner = vec![0usize; n];
    for (index, a) in engine.grid.atoms.iter().enumerate() {
        for slot in owner
            .iter_mut()
            .skip(a.first)
            .take(a.radial.len() * a.angular)
        {
            *slot = index;
        }
    }
    let only = Terms {
        weight_derivative: terms.weight_derivative.clone(),
        scalar: terms.density.clone(),
        vector,
        kinetic: vec![],
    };
    let zero: Vec<DMatrix<R>> = vec![];
    let (_, pulay, mut grid_term) = gradient_of_terms(
        engine,
        basis,
        None,
        spins,
        &zero,
        Some(&only),
        Part::All,
        None,
        None,
    )?;
    let pair = super::nonlocal::pair_forces(
        &engine.grid.points,
        &engine.grid.weight,
        (&total, &sigma),
        (b, R::WEIGHT_CUTOFF),
        (&owner, atoms),
    );
    for (g, p) in grid_term.iter_mut().zip(&pair) {
        *g += *p;
    }
    Ok((pulay, grid_term))
}
