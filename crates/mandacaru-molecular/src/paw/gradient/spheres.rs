//! The terms of the gradient that sum over the atoms' short-range spheres or
//! over the grid with a field centered on an atom: the short-range local
//! potential, the long-range ionic potential and the partial core density.
use super::{
    super::{
        distance, local_sphere, long_range_in, sphere_pieces, squared_from, PieceBytes, Setup,
        SphereNodes, LOCAL,
    },
    radial::{core_slope_in, long_range_slope_in},
    Occupied,
};
use crate::{real::MolecularReal, MolecularIntegrals};
use mandacaru_basis::RadialMemo;
use mandacaru_math::{product, projection::Series, Context, Error, Reservation, Result};
use mandacaru_models::grid_xc::{chunked_sum, RunningSum};
use nalgebra::{DMatrix, DMatrixView};

/// The bytes of the list of the `reached` functions that reach a sphere (one index and one
/// squared support radius each), which a piece builds for itself.
fn list_bytes(reached: usize) -> Result<usize> {
    product(&[reached, size_of::<(usize, f64)>()])
}

/// The bytes a piece of [`local_force`] holds besides its result (one force): the amplitudes of
/// the `m` basis functions at a point and their weighted sums, and the list of the `reached`
/// functions that reach the sphere.
fn force_scratch<R: MolecularReal>(m: usize, reached: usize) -> Result<usize> {
    product(&[m, 2, size_of::<R>()])?
        .checked_add(list_bytes(reached)?)
        .ok_or(Error::Overflow)
}

/// The bytes a piece of [`local_pairs`] holds besides its result (three matrices of the `reached`
/// functions, which the window of the run reserves): the block of values and the three blocks of
/// slopes of [`LOCAL_BLOCK`] points, the transposed block that each product forms, and the list
/// of the functions that reach the sphere.
fn pair_scratch<R: MolecularReal>(reached: usize) -> Result<usize> {
    product(&[reached, LOCAL_BLOCK, 5, size_of::<R>()])?
        .checked_add(list_bytes(reached)?)
        .ok_or(Error::Overflow)
}

/// The scratch of one piece of [`local_force`]: reserved from the context at [`force_scratch`]
/// before anything is allocated, and reachable only through this type, so a piece cannot hold
/// buffers it has not reserved. `reached` yields the functions that reach the sphere.
struct ForceScratch<R: MolecularReal> {
    phi: Vec<R>,
    half: Vec<R>,
    active: Vec<(usize, R)>,
    _bytes: Reservation,
}
impl<R: MolecularReal> ForceScratch<R> {
    fn new(
        ctx: &Context,
        m: usize,
        reached: impl Iterator<Item = (usize, R)> + Clone,
    ) -> Result<Self> {
        let bytes = ctx.reserve(force_scratch::<R>(m, reached.clone().count())?)?;
        Ok(Self {
            phi: vec![R::ZERO; m],
            half: vec![R::ZERO; m],
            active: reached.collect(),
            _bytes: bytes,
        })
    }
}

/// The scratch of one piece of [`local_pairs`], reserved at [`pair_scratch`] before it is
/// allocated and reachable only through this type: the list of the functions that reach the
/// sphere, the block of values and the three blocks of slopes.
struct PairScratch<R: MolecularReal> {
    active: Vec<(usize, R)>,
    values: Vec<R>,
    slopes: [Vec<R>; 3],
    _bytes: Reservation,
}
impl<R: MolecularReal> PairScratch<R> {
    fn new(ctx: &Context, reached: impl Iterator<Item = (usize, R)> + Clone) -> Result<Self> {
        let count = reached.clone().count();
        let bytes = ctx.reserve(pair_scratch::<R>(count)?)?;
        Ok(Self {
            active: reached.collect(),
            values: vec![R::ZERO; count * LOCAL_BLOCK],
            slopes: [(); 3].map(|_| vec![R::ZERO; count * LOCAL_BLOCK]),
            _bytes: bytes,
        })
    }
}

/// The force from `sum_o f_o <o| V^sr |o>`, with `V^sr` the short-range part of
/// the local ionic potential integrated on a sphere around each atom. Moving
/// the atom moves the sphere and its functions together; the functions of
/// another atom stay behind. The setup's potential, the quadrature and the basis functions at
/// its points are float64 tables, rounded once where they meet the orbitals.
pub(super) fn local_force<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
) -> Result<Vec<R>> {
    let m = integrals.m();
    let positions = integrals.geometry.positions();
    let pos: Vec<[R; 3]> = positions.iter().map(|p| p.map(R::constant)).collect();
    let n_atoms = setup.atoms.len();

    let compute_piece = |a: usize, nodes: &SphereNodes, piece: usize| -> Result<Vec<R>> {
        let s = setup.atoms[a];
        let species = &setup.species[s];
        let sigma = setup.species_sigma(s, &integrals.grid);
        let sigma_r = R::constant(sigma);
        let (radius, _) = local_sphere::<R>(species, sigma);
        // The scratch is reserved before it is allocated; the force is the result, which the
        // window of the run reserves.
        let ForceScratch {
            mut phi,
            mut half,
            active: active_orbitals,
            _bytes: _scratch,
        } = ForceScratch::<R>::new(
            &integrals.context,
            m,
            reach(integrals, pos[a], R::constant(radius)),
        )?;
        let mut local_force = vec![Series::<R>::new(); 3 * positions.len()];
        let mut memo = RadialMemo::<R>::default();
        let charge = R::constant(species.charge);
        // `g(r)` is radial: formed once per radius, not once per direction.
        let mut radial = (R::constant(f64::NAN), R::ZERO);
        nodes.visit_in(piece, |offset: [R; 3], r: R, weight: R| {
            if r != radial.0 {
                radial = (r, species.local_in(r) - long_range_in(charge, sigma_r, r));
            }
            let g_r = radial.1;
            if g_r.mag() < R::constant(1e-15) {
                return Ok(());
            }
            let g = weight * g_r;
            let point: [R; 3] = std::array::from_fn(|i| pos[a][i] + offset[i]);
            phi.fill(R::ZERO);
            for &(i, support2) in &active_orbitals {
                let orbital = &integrals.basis.orbitals[i];
                if squared_from(point, orbital) <= support2 {
                    phi[i] = orbital.evaluate_with_in(point, &mut memo);
                }
            }
            half.fill(R::ZERO);
            for o in occupied {
                let amplitude: R =
                    chunked_sum(active_orbitals.iter().map(|&(i, _)| o.ao[i] * phi[i]));
                if amplitude == R::ZERO {
                    continue;
                }
                for &(i, _) in &active_orbitals {
                    half[i] += o.weight * o.ao[i] * amplitude;
                }
            }
            for &(i, support2) in &active_orbitals {
                let h = half[i];
                if h == R::ZERO {
                    continue;
                }
                let orbital = &integrals.basis.orbitals[i];
                if squared_from(point, orbital) > support2 {
                    continue;
                }
                let gradient = orbital.gradient_with_in(point, &mut memo);
                for axis in 0..3 {
                    let value = R::constant(2.) * g * h * gradient[axis];
                    local_force[3 * a + axis].add(value);
                    local_force[3 * orbital.atom + axis].add(-value);
                }
            }
            Ok(())
        })?;
        Ok(local_force.iter().map(|series| series.value()).collect())
    };

    let mut total = vec![R::ZERO; 3 * positions.len()];
    let mut running = 0;
    for a in 0..n_atoms {
        let s = setup.atoms[a];
        let sigma = setup.species_sigma(s, &integrals.grid);
        let (radius, _) = local_sphere::<R>(&setup.species[s], sigma);
        let reached = reach(integrals, pos[a], R::constant(radius)).count();
        running = running.max(force_scratch::<R>(m, reached)?);
    }
    sphere_pieces(
        &integrals.context,
        "force local sphere pieces",
        n_atoms,
        LOCAL,
        PieceBytes {
            running,
            // A result is one force.
            held: size_of::<R>() * total.len(),
        },
        |a| {
            let s = setup.atoms[a];
            local_sphere::<R>(&setup.species[s], setup.species_sigma(s, &integrals.grid))
        },
        compute_piece,
        |_, part| {
            for (tot, val) in total.iter_mut().zip(part) {
                *tot += val;
            }
            Ok(())
        },
    )?;
    Ok(total)
}

/// The basis functions some image of which reaches the sphere of radius `radius` about `center`,
/// each with the square of its support radius.
fn active<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    center: [R; 3],
    radius: R,
) -> Vec<(usize, R)> {
    reach(integrals, center, radius).collect()
}

/// The functions of [`active`], one at a time: a count of them allocates nothing.
fn reach<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    center: [R; 3],
    radius: R,
) -> impl Iterator<Item = (usize, R)> + Clone + '_ {
    integrals
        .basis
        .orbitals
        .iter()
        .enumerate()
        .filter_map(move |(i, orbital)| {
            let r_cut = match &orbital.radial {
                mandacaru_basis::Radial::Tabulated(table) => {
                    R::constant(*table.knots.as_slice().last().unwrap_or(&f64::INFINITY))
                }
                _ => R::constant(f64::INFINITY),
            };
            let d = distance(center, orbital.center.map(R::constant));
            if d <= radius + r_cut {
                Some((
                    i,
                    if r_cut.is_finite_value() {
                        r_cut * r_cut
                    } else {
                        r_cut
                    },
                ))
            } else {
                None
            }
        })
}

/// The short-range local potential's pair integrals around one atom: the basis functions that reach
/// its sphere (`orbitals`) and, per axis, `pairs[(s, t)] = sum_p 2 g(p) d phi_s(p) / d axis phi_t(p)`
/// over the quadrature of the sphere. [`local_apply`] contracts it with a density matrix.
pub(super) struct LocalPairs<R: MolecularReal = f64> {
    pub orbitals: Vec<usize>,
    pub pairs: [DMatrix<R>; 3],
}

impl<R: MolecularReal> LocalPairs<R> {
    pub fn bytes(&self) -> usize {
        8 * self.orbitals.len() + size_of::<R>() * 3 * self.pairs[0].len()
    }
}

/// The points of the sphere whose basis values are formed at once before they are contracted.
const LOCAL_BLOCK: usize = 256;

/// [`local_force`] split at the density: the pair integrals of every atom's sphere, which depend on
/// the model and the geometry alone. `local_apply(.., D)` is the force of the density matrix `D`.
pub(super) fn local_pairs<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
) -> Result<Vec<LocalPairs<R>>> {
    let pos: Vec<[R; 3]> = integrals
        .geometry
        .positions()
        .iter()
        .map(|p| p.map(R::constant))
        .collect();
    let n_atoms = setup.atoms.len();
    let sigma = setup.ion_width(&integrals.grid);
    let sigma_r = R::constant(sigma);

    let active_of = |a: usize| {
        let species = &setup.species[setup.atoms[a]];
        active(
            integrals,
            pos[a],
            R::constant(local_sphere::<R>(species, sigma).0),
        )
    };
    let reached_in = |a: usize| {
        let species = &setup.species[setup.atoms[a]];
        reach(
            integrals,
            pos[a],
            R::constant(local_sphere::<R>(species, sigma).0),
        )
    };
    let reached_of = |a: usize| reached_in(a).count();
    let compute_piece = |a: usize, nodes: &SphereNodes, piece: usize| -> Result<[DMatrix<R>; 3]> {
        let species = &setup.species[setup.atoms[a]];
        // The scratch is reserved before it is allocated; the three matrices are the result,
        // which the window of the run reserves.
        let PairScratch {
            active,
            mut values,
            mut slopes,
            _bytes: _scratch,
        } = PairScratch::<R>::new(&integrals.context, reached_in(a))?;
        let na = active.len();
        let mut pairs = [(); 3].map(|_| DMatrix::<R>::zeros(na, na));
        let mut held = 0;
        let flush =
            |held: usize, values: &[R], slopes: &[Vec<R>; 3], pairs: &mut [DMatrix<R>; 3]| {
                if held == 0 {
                    return;
                }
                let phi = DMatrixView::from_slice(&values[..na * held], na, held);
                for (axis, pair) in pairs.iter_mut().enumerate() {
                    let gradient = DMatrixView::from_slice(&slopes[axis][..na * held], na, held);
                    pair.gemm(R::ONE, &gradient, &phi.transpose(), R::ONE);
                }
            };
        let mut memo = RadialMemo::<R>::default();
        let charge = R::constant(species.charge);
        // `g(r)` is radial: formed once per radius, not once per direction.
        let mut radial = (R::constant(f64::NAN), R::ZERO);
        nodes.visit_in(piece, |offset: [R; 3], r: R, weight: R| {
            if r != radial.0 {
                radial = (r, species.local_in(r) - long_range_in(charge, sigma_r, r));
            }
            let g_r = radial.1;
            if g_r.mag() < R::constant(1e-15) {
                return Ok(());
            }
            let g = weight * g_r;
            let point: [R; 3] = std::array::from_fn(|i| pos[a][i] + offset[i]);
            for (t, &(i, support2)) in active.iter().enumerate() {
                let orbital = &integrals.basis.orbitals[i];
                let slot = held * na + t;
                if squared_from(point, orbital) <= support2 {
                    values[slot] = orbital.evaluate_with_in(point, &mut memo);
                    let gradient = orbital.gradient_with_in(point, &mut memo);
                    for axis in 0..3 {
                        slopes[axis][slot] = R::constant(2.) * g * gradient[axis];
                    }
                } else {
                    values[slot] = R::ZERO;
                    for slope in &mut slopes {
                        slope[slot] = R::ZERO;
                    }
                }
            }
            held += 1;
            if held == LOCAL_BLOCK {
                flush(held, &values, &slopes, &mut pairs);
                held = 0;
            }
            Ok(())
        })?;
        flush(held, &values, &slopes, &mut pairs);
        Ok(pairs)
    };

    let mut out: Vec<LocalPairs<R>> = (0..n_atoms)
        .map(|a| {
            let na = active_of(a).len();
            LocalPairs {
                orbitals: active_of(a).iter().map(|&(i, _)| i).collect(),
                pairs: [(); 3].map(|_| DMatrix::<R>::zeros(na, na)),
            }
        })
        .collect();
    let mut running = 0;
    for a in 0..n_atoms {
        running = running.max(pair_scratch::<R>(reached_of(a))?);
    }
    sphere_pieces(
        &integrals.context,
        "force local pair pieces",
        n_atoms,
        LOCAL,
        PieceBytes {
            running,
            // A result is three matrices of the functions that reach the sphere.
            held: out
                .iter()
                .map(|around| 3 * size_of::<R>() * around.orbitals.len().pow(2))
                .max()
                .unwrap_or(0),
        },
        |a| local_sphere::<R>(&setup.species[setup.atoms[a]], sigma),
        compute_piece,
        |a, part| {
            for (total, piece) in out[a].pairs.iter_mut().zip(part) {
                *total += piece;
            }
            Ok(())
        },
    )?;
    Ok(out)
}

/// The force of [`local_force`] for the density matrix `density` (`sum_o weight_o a_o a_o^T`), from
/// the `pairs` of [`local_pairs`].
pub(super) fn local_apply<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    pairs: &[LocalPairs<R>],
    density: &DMatrix<R>,
) -> Vec<R> {
    let mut force = vec![R::ZERO; 3 * integrals.geometry.positions().len()];
    for (a, around) in pairs.iter().enumerate() {
        for (axis, pair) in around.pairs.iter().enumerate() {
            for (s, &i) in around.orbitals.iter().enumerate() {
                let value: R = chunked_sum(
                    around
                        .orbitals
                        .iter()
                        .enumerate()
                        .map(|(t, &j)| density[(i, j)] * pair[(s, t)]),
                );
                force[3 * a + axis] += value;
                force[3 * integrals.basis.orbitals[i].atom + axis] -= value;
            }
        }
    }
    force
}

/// The force from moving the long-range ionic potential of each atom against
/// the valence density `rho`.
pub(super) fn external_force<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    rho: &[R],
) -> Vec<R> {
    let pos: Vec<[R; 3]> = integrals
        .geometry
        .positions()
        .iter()
        .map(|p| p.map(R::constant))
        .collect();
    let dv = R::constant(integrals.grid.index.dv());
    let sigma = R::constant(setup.ion_width(&integrals.grid));
    let mut force = (0..3 * pos.len())
        .map(|_| RunningSum::<R>::new())
        .collect::<Vec<_>>();
    for (k, &density) in rho.iter().enumerate() {
        if density == R::ZERO {
            continue;
        }
        let point = integrals.grid.point(k).map(R::constant);
        for (a, &s) in setup.atoms.iter().enumerate() {
            let delta: [R; 3] = std::array::from_fn(|i| point[i] - pos[a][i]);
            let d = distance(delta, [R::ZERO; 3]);
            if d == R::ZERO {
                continue;
            }
            let slope = long_range_slope_in(R::constant(setup.species[s].charge), sigma, d);
            for axis in 0..3 {
                force[3 * a + axis].add(-(dv * density * slope * delta[axis] / d));
            }
        }
    }
    force.iter().map(|s| s.value()).collect()
}

/// The force from moving the partial core density of each atom against what
/// it feels: `potential` (`n` values, half the core in each spin already
/// folded in) and, for a meta-GGA, the kinetic-energy-density potential `tau`
/// against the core's kinetic energy density.
pub(super) fn core_force<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    potential: &[R],
    tau: Option<&[R]>,
) -> Vec<R> {
    let positions = integrals.geometry.positions();
    let dv = R::constant(integrals.grid.index.dv());
    // The box of grid indices an atom's table reaches is bookkeeping in the geometry's own
    // numbers; at float32 it is one cell wider on every side (see `place_cores`).
    let margin: isize =
        if <R as mandacaru_math::Real>::PRECISION == mandacaru_math::storage::Precision::Float32 {
            1
        } else {
            0
        };
    let shape = integrals.grid.index.shape();
    let [_, ny, nz] = shape;
    let inv_step = integrals
        .grid
        .step
        .try_inverse()
        .unwrap_or(nalgebra::Matrix3::identity());
    let row_norms = [
        (inv_step[(0, 0)].powi(2) + inv_step[(0, 1)].powi(2) + inv_step[(0, 2)].powi(2)).sqrt(),
        (inv_step[(1, 0)].powi(2) + inv_step[(1, 1)].powi(2) + inv_step[(1, 2)].powi(2)).sqrt(),
        (inv_step[(2, 0)].powi(2) + inv_step[(2, 1)].powi(2) + inv_step[(2, 2)].powi(2)).sqrt(),
    ];
    let mut force = (0..3 * positions.len())
        .map(|_| RunningSum::<R>::new())
        .collect::<Vec<_>>();
    for (a, &s) in setup.atoms.iter().enumerate() {
        let center = positions[a];
        let r_core = *setup.species[s]
            .xc_core
            .knots
            .as_slice()
            .last()
            .unwrap_or(&0.0);
        let r_tau = if tau.is_some() {
            *setup.species[s]
                .xc_core_tau
                .knots
                .as_slice()
                .last()
                .unwrap_or(&0.0)
        } else {
            0.0
        };
        let r_cut = r_core.max(r_tau);
        if r_cut <= 0. {
            continue;
        }
        let c_center = inv_step
            * (nalgebra::Vector3::from(center) - nalgebra::Vector3::from(integrals.grid.origin));
        let mut min_idx = [0; 3];
        let mut max_idx = [0; 3];
        let mut inside = true;
        for d in 0..3 {
            let delta = r_cut * row_norms[d];
            let mn = ((c_center[d] - delta).floor() as isize - margin).max(0) as usize;
            let mx = (c_center[d] + delta).ceil() as isize + margin;
            if mx < 0 {
                inside = false;
                break;
            }
            let mx = (mx as usize).min(shape[d] - 1);
            if mn > mx {
                inside = false;
                break;
            }
            min_idx[d] = mn;
            max_idx[d] = mx;
        }
        if !inside {
            continue;
        }
        let (center, r_cut) = (center.map(R::constant), R::constant(r_cut));
        for ix in min_idx[0]..=max_idx[0] {
            for iy in min_idx[1]..=max_idx[1] {
                let base = (ix * ny + iy) * nz;
                for iz in min_idx[2]..=max_idx[2] {
                    let k = base + iz;
                    let point = integrals.grid.point(k).map(R::constant);
                    let delta: [R; 3] = std::array::from_fn(|i| point[i] - center[i]);
                    let d = distance(delta, [R::ZERO; 3]);
                    if d == R::ZERO || d > r_cut {
                        continue;
                    }
                    let (_, slope) = core_slope_in(&setup.species[s].xc_core, d);
                    let tau_slope = tau.map_or(R::ZERO, |_| {
                        core_slope_in(&setup.species[s].xc_core_tau, d).1
                    });
                    let weight = potential[k] * slope + tau.map_or(R::ZERO, |t| t[k]) * tau_slope;
                    if weight == R::ZERO {
                        continue;
                    }
                    for axis in 0..3 {
                        force[3 * a + axis].add(-(dv * weight * delta[axis] / d));
                    }
                }
            }
        }
    }
    force.iter().map(|s| s.value()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scratch_of_a_piece_is_its_blocks_and_its_list() {
        // The pair integrals: the values, three axes of slopes and the transposed values that
        // each product forms, five blocks of `reached x 256` doubles, and the list.
        assert_eq!(pair_scratch::<f64>(10).unwrap(), 5 * 10 * 256 * 8 + 10 * 16);
        // The force: two vectors of the `m` functions, and the list.
        assert_eq!(
            force_scratch::<f64>(100, 10).unwrap(),
            2 * 100 * 8 + 10 * 16
        );
        // In float32 the blocks and the vectors are half as wide, the list is the same.
        assert_eq!(pair_scratch::<f32>(10).unwrap(), 5 * 10 * 256 * 4 + 10 * 16);
        assert_eq!(
            force_scratch::<f32>(100, 10).unwrap(),
            2 * 100 * 4 + 10 * 16
        );
        assert_eq!(pair_scratch::<f64>(0).unwrap(), 0);
        assert!(matches!(
            pair_scratch::<f64>(usize::MAX),
            Err(Error::Overflow)
        ));
        assert!(matches!(
            force_scratch::<f64>(usize::MAX, 1),
            Err(Error::Overflow)
        ));
    }

    /// Ten functions that reach a sphere, as the pieces' `reach` yields them.
    fn reached() -> impl Iterator<Item = (usize, f64)> + Clone {
        (0..10).map(|i| (i, 1.5))
    }

    /// What a context with exactly `bytes` free does with a piece's scratch: the figure is held
    /// while the scratch lives and given back with it, and one byte less refuses by name.
    fn assert_reserved<T>(bytes: usize, build: impl Fn(&Context) -> Result<T>, hold: impl Fn(&T)) {
        let ctx = Context::new(Some(1), bytes).unwrap();
        let scratch = build(&ctx).unwrap();
        assert_eq!(ctx.memory_used(), bytes);
        hold(&scratch);
        drop(scratch);
        assert_eq!(ctx.memory_used(), 0);
        let ctx = Context::new(Some(1), bytes - 1).unwrap();
        match build(&ctx) {
            Err(Error::Budget {
                requested,
                available,
            }) => assert_eq!((requested, available), (bytes, bytes - 1)),
            Err(other) => panic!("expected a refusal by the budget, got {other:?}"),
            Ok(_) => panic!("a budget one byte short held the scratch"),
        }
        assert_eq!(ctx.memory_used(), 0);
    }

    #[test]
    fn the_scratch_of_a_piece_of_the_pairs_is_reserved_at_its_figure_before_it_is_allocated() {
        assert_reserved(
            pair_scratch::<f64>(10).unwrap(),
            |ctx| PairScratch::<f64>::new(ctx, reached()),
            |scratch| {
                assert_eq!(scratch.active.len(), 10);
                assert_eq!(scratch.values.len(), 10 * LOCAL_BLOCK);
                assert!(scratch.slopes.iter().all(|s| s.len() == 10 * LOCAL_BLOCK));
            },
        );
    }

    #[test]
    fn the_scratch_of_a_piece_of_the_force_is_reserved_at_its_figure_before_it_is_allocated() {
        assert_reserved(
            force_scratch::<f64>(100, 10).unwrap(),
            |ctx| ForceScratch::<f64>::new(ctx, 100, reached()),
            |scratch| {
                assert_eq!(scratch.active.len(), 10);
                assert_eq!((scratch.phi.len(), scratch.half.len()), (100, 100));
            },
        );
    }
}
