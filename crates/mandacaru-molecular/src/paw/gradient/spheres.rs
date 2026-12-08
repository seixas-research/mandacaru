//! The terms of the gradient that sum over the atoms' short-range spheres or
//! over the grid with a field centered on an atom: the short-range local
//! potential, the long-range ionic potential and the partial core density.
use super::{
    super::{
        distance, local_sphere, long_range, sphere_pieces, PieceBytes, Setup, SphereNodes, LOCAL,
    },
    radial::{core_slope, long_range_slope},
    Occupied,
};
use crate::MolecularIntegrals;
use mandacaru_basis::RadialMemo;
use mandacaru_math::{product, Context, Error, Reservation, Result};
use nalgebra::{DMatrix, DMatrixView};

/// The bytes of the list of the `reached` functions that reach a sphere (one index and one
/// squared support radius each), which a piece builds for itself.
fn list_bytes(reached: usize) -> Result<usize> {
    product(&[reached, size_of::<(usize, f64)>()])
}

/// The bytes a piece of [`local_force`] holds besides its result (one force): the amplitudes of
/// the `m` basis functions at a point and their weighted sums, and the list of the `reached`
/// functions that reach the sphere.
fn force_scratch(m: usize, reached: usize) -> Result<usize> {
    product(&[m, 2, size_of::<f64>()])?
        .checked_add(list_bytes(reached)?)
        .ok_or(Error::Overflow)
}

/// The bytes a piece of [`local_pairs`] holds besides its result (three matrices of the `reached`
/// functions, which the window of the run reserves): the block of values and the three blocks of
/// slopes of [`LOCAL_BLOCK`] points, the transposed block that each product forms, and the list
/// of the functions that reach the sphere.
fn pair_scratch(reached: usize) -> Result<usize> {
    product(&[reached, LOCAL_BLOCK, 5, size_of::<f64>()])?
        .checked_add(list_bytes(reached)?)
        .ok_or(Error::Overflow)
}

/// The scratch of one piece of [`local_force`]: reserved from the context at [`force_scratch`]
/// before anything is allocated, and reachable only through this type, so a piece cannot hold
/// buffers it has not reserved. `reached` yields the functions that reach the sphere.
struct ForceScratch {
    phi: Vec<f64>,
    half: Vec<f64>,
    active: Vec<(usize, f64)>,
    _bytes: Reservation,
}
impl ForceScratch {
    fn new(
        ctx: &Context,
        m: usize,
        reached: impl Iterator<Item = (usize, f64)> + Clone,
    ) -> Result<Self> {
        let bytes = ctx.reserve(force_scratch(m, reached.clone().count())?)?;
        Ok(Self {
            phi: vec![0.; m],
            half: vec![0.; m],
            active: reached.collect(),
            _bytes: bytes,
        })
    }
}

/// The scratch of one piece of [`local_pairs`], reserved at [`pair_scratch`] before it is
/// allocated and reachable only through this type: the list of the functions that reach the
/// sphere, the block of values and the three blocks of slopes.
struct PairScratch {
    active: Vec<(usize, f64)>,
    values: Vec<f64>,
    slopes: [Vec<f64>; 3],
    _bytes: Reservation,
}
impl PairScratch {
    fn new(ctx: &Context, reached: impl Iterator<Item = (usize, f64)> + Clone) -> Result<Self> {
        let count = reached.clone().count();
        let bytes = ctx.reserve(pair_scratch(count)?)?;
        Ok(Self {
            active: reached.collect(),
            values: vec![0.; count * LOCAL_BLOCK],
            slopes: [(); 3].map(|_| vec![0.; count * LOCAL_BLOCK]),
            _bytes: bytes,
        })
    }
}

/// The width of the Gaussian that splits the ionic potential in the setup.
pub(super) fn sigma(integrals: &MolecularIntegrals) -> f64 {
    1.4 * integrals.grid.spacings().into_iter().fold(0., f64::max)
}

/// The force from `sum_o f_o <o| V^sr |o>`, with `V^sr` the short-range part of
/// the local ionic potential integrated on a sphere around each atom. Moving
/// the atom moves the sphere and its functions together; the functions of
/// another atom stay behind.
pub(super) fn local_force(
    setup: &Setup,
    integrals: &MolecularIntegrals,
    occupied: &[Occupied],
) -> Result<Vec<f64>> {
    let m = integrals.m();
    let positions = integrals.geometry.positions();
    let n_atoms = setup.atoms.len();
    let sigma = sigma(integrals);

    let compute_piece = |a: usize, nodes: &SphereNodes, piece: usize| -> Result<Vec<f64>> {
        let s = setup.atoms[a];
        let species = &setup.species[s];
        let (radius, _) = local_sphere(species, sigma);
        // The scratch is reserved before it is allocated; the force is the result, which the
        // window of the run reserves.
        let ForceScratch {
            mut phi,
            mut half,
            active: active_orbitals,
            _bytes: _scratch,
        } = ForceScratch::new(
            &integrals.context,
            m,
            reach(integrals, positions[a], radius),
        )?;
        let mut local_force = vec![0.; 3 * positions.len()];
        let mut memo = RadialMemo::default();
        // `g(r)` is radial: formed once per radius, not once per direction.
        let mut radial = (f64::NAN, 0.);
        nodes.visit(piece, |offset, r, weight| {
            if r != radial.0 {
                radial = (r, species.local(r) - long_range(species.charge, sigma, r));
            }
            let g_r = radial.1;
            if g_r.abs() < 1e-15 {
                return Ok(());
            }
            let g = weight * g_r;
            let point = std::array::from_fn(|i| positions[a][i] + offset[i]);
            phi.fill(0.);
            for &(i, support2) in &active_orbitals {
                let orbital = &integrals.basis.orbitals[i];
                let r2 = (point[0] - orbital.center[0]).powi(2)
                    + (point[1] - orbital.center[1]).powi(2)
                    + (point[2] - orbital.center[2]).powi(2);
                if r2 <= support2 {
                    phi[i] = orbital.evaluate_with(point, &mut memo);
                }
            }
            half.fill(0.);
            for o in occupied {
                let amplitude: f64 = active_orbitals.iter().map(|&(i, _)| o.ao[i] * phi[i]).sum();
                if amplitude == 0. {
                    continue;
                }
                for &(i, _) in &active_orbitals {
                    half[i] += o.weight * o.ao[i] * amplitude;
                }
            }
            for &(i, support2) in &active_orbitals {
                let h = half[i];
                if h == 0. {
                    continue;
                }
                let orbital = &integrals.basis.orbitals[i];
                let r2 = (point[0] - orbital.center[0]).powi(2)
                    + (point[1] - orbital.center[1]).powi(2)
                    + (point[2] - orbital.center[2]).powi(2);
                if r2 > support2 {
                    continue;
                }
                let gradient = orbital.gradient_with(point, &mut memo);
                for axis in 0..3 {
                    let value = 2. * g * h * gradient[axis];
                    local_force[3 * a + axis] += value;
                    local_force[3 * orbital.atom + axis] -= value;
                }
            }
            Ok(())
        })?;
        Ok(local_force)
    };

    let mut total = vec![0.; 3 * positions.len()];
    let mut running = 0;
    for a in 0..n_atoms {
        let (radius, _) = local_sphere(&setup.species[setup.atoms[a]], sigma);
        let reached = reach(integrals, positions[a], radius).count();
        running = running.max(force_scratch(m, reached)?);
    }
    sphere_pieces(
        &integrals.context,
        "force local sphere pieces",
        n_atoms,
        LOCAL,
        PieceBytes {
            running,
            // A result is one force.
            held: 8 * total.len(),
        },
        |a| local_sphere(&setup.species[setup.atoms[a]], sigma),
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
fn active(integrals: &MolecularIntegrals, center: [f64; 3], radius: f64) -> Vec<(usize, f64)> {
    reach(integrals, center, radius).collect()
}

/// The functions of [`active`], one at a time: a count of them allocates nothing.
fn reach(
    integrals: &MolecularIntegrals,
    center: [f64; 3],
    radius: f64,
) -> impl Iterator<Item = (usize, f64)> + Clone + '_ {
    integrals
        .basis
        .orbitals
        .iter()
        .enumerate()
        .filter_map(move |(i, orbital)| {
            let r_cut = match &orbital.radial {
                mandacaru_basis::Radial::Tabulated(table) => {
                    *table.knots.as_slice().last().unwrap_or(&f64::INFINITY)
                }
                _ => f64::INFINITY,
            };
            let d = distance(center, orbital.center);
            if d <= radius + r_cut {
                Some((
                    i,
                    if r_cut.is_finite() {
                        r_cut * r_cut
                    } else {
                        f64::INFINITY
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
pub(super) struct LocalPairs {
    pub orbitals: Vec<usize>,
    pub pairs: [DMatrix<f64>; 3],
}

impl LocalPairs {
    pub fn bytes(&self) -> usize {
        8 * (self.orbitals.len() + 3 * self.pairs[0].len())
    }
}

/// The points of the sphere whose basis values are formed at once before they are contracted.
const LOCAL_BLOCK: usize = 256;

/// [`local_force`] split at the density: the pair integrals of every atom's sphere, which depend on
/// the model and the geometry alone. `local_apply(.., D)` is the force of the density matrix `D`.
pub(super) fn local_pairs(
    setup: &Setup,
    integrals: &MolecularIntegrals,
) -> Result<Vec<LocalPairs>> {
    let positions = integrals.geometry.positions();
    let n_atoms = setup.atoms.len();
    let sigma = sigma(integrals);

    let active_of = |a: usize| {
        let species = &setup.species[setup.atoms[a]];
        active(integrals, positions[a], local_sphere(species, sigma).0)
    };
    let reached_in = |a: usize| {
        let species = &setup.species[setup.atoms[a]];
        reach(integrals, positions[a], local_sphere(species, sigma).0)
    };
    let reached_of = |a: usize| reached_in(a).count();
    let compute_piece = |a: usize,
                         nodes: &SphereNodes,
                         piece: usize|
     -> Result<[DMatrix<f64>; 3]> {
        let species = &setup.species[setup.atoms[a]];
        // The scratch is reserved before it is allocated; the three matrices are the result,
        // which the window of the run reserves.
        let PairScratch {
            active,
            mut values,
            mut slopes,
            _bytes: _scratch,
        } = PairScratch::new(&integrals.context, reached_in(a))?;
        let na = active.len();
        let mut pairs = [(); 3].map(|_| DMatrix::<f64>::zeros(na, na));
        let mut held = 0;
        let flush =
            |held: usize, values: &[f64], slopes: &[Vec<f64>; 3], pairs: &mut [DMatrix<f64>; 3]| {
                if held == 0 {
                    return;
                }
                let phi = DMatrixView::from_slice(&values[..na * held], na, held);
                for (axis, pair) in pairs.iter_mut().enumerate() {
                    let gradient = DMatrixView::from_slice(&slopes[axis][..na * held], na, held);
                    pair.gemm(1., &gradient, &phi.transpose(), 1.);
                }
            };
        let mut memo = RadialMemo::default();
        // `g(r)` is radial: formed once per radius, not once per direction.
        let mut radial = (f64::NAN, 0.);
        nodes.visit(piece, |offset, r, weight| {
            if r != radial.0 {
                radial = (r, species.local(r) - long_range(species.charge, sigma, r));
            }
            let g_r = radial.1;
            if g_r.abs() < 1e-15 {
                return Ok(());
            }
            let g = weight * g_r;
            let point = std::array::from_fn(|i| positions[a][i] + offset[i]);
            for (t, &(i, support2)) in active.iter().enumerate() {
                let orbital = &integrals.basis.orbitals[i];
                let r2 = (point[0] - orbital.center[0]).powi(2)
                    + (point[1] - orbital.center[1]).powi(2)
                    + (point[2] - orbital.center[2]).powi(2);
                let slot = held * na + t;
                if r2 <= support2 {
                    values[slot] = orbital.evaluate_with(point, &mut memo);
                    let gradient = orbital.gradient_with(point, &mut memo);
                    for axis in 0..3 {
                        slopes[axis][slot] = 2. * g * gradient[axis];
                    }
                } else {
                    values[slot] = 0.;
                    for slope in &mut slopes {
                        slope[slot] = 0.;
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

    let mut out: Vec<LocalPairs> = (0..n_atoms)
        .map(|a| {
            let na = active_of(a).len();
            LocalPairs {
                orbitals: active_of(a).iter().map(|&(i, _)| i).collect(),
                pairs: [(); 3].map(|_| DMatrix::<f64>::zeros(na, na)),
            }
        })
        .collect();
    let mut running = 0;
    for a in 0..n_atoms {
        running = running.max(pair_scratch(reached_of(a))?);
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
                .map(|around| 24 * around.orbitals.len().pow(2))
                .max()
                .unwrap_or(0),
        },
        |a| local_sphere(&setup.species[setup.atoms[a]], sigma),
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
pub(super) fn local_apply(
    integrals: &MolecularIntegrals,
    pairs: &[LocalPairs],
    density: &DMatrix<f64>,
) -> Vec<f64> {
    let mut force = vec![0.; 3 * integrals.geometry.positions().len()];
    for (a, around) in pairs.iter().enumerate() {
        for (axis, pair) in around.pairs.iter().enumerate() {
            for (s, &i) in around.orbitals.iter().enumerate() {
                let value: f64 = around
                    .orbitals
                    .iter()
                    .enumerate()
                    .map(|(t, &j)| density[(i, j)] * pair[(s, t)])
                    .sum();
                force[3 * a + axis] += value;
                force[3 * integrals.basis.orbitals[i].atom + axis] -= value;
            }
        }
    }
    force
}

/// The force from moving the long-range ionic potential of each atom against
/// the valence density `rho`.
pub(super) fn external_force(
    setup: &Setup,
    integrals: &MolecularIntegrals,
    rho: &[f64],
) -> Vec<f64> {
    let positions = integrals.geometry.positions();
    let dv = integrals.grid.index.dv();
    let sigma = sigma(integrals);
    let mut force = vec![0.; 3 * positions.len()];
    for (k, &density) in rho.iter().enumerate() {
        if density == 0. {
            continue;
        }
        let point = integrals.grid.point(k);
        for (a, &s) in setup.atoms.iter().enumerate() {
            let delta: [f64; 3] = std::array::from_fn(|i| point[i] - positions[a][i]);
            let d = distance(delta, [0.; 3]);
            if d == 0. {
                continue;
            }
            let slope = long_range_slope(setup.species[s].charge, sigma, d);
            for axis in 0..3 {
                force[3 * a + axis] -= dv * density * slope * delta[axis] / d;
            }
        }
    }
    force
}

/// The force from moving the partial core density of each atom against what
/// it feels: `potential` (`n` values, half the core in each spin already
/// folded in) and, for a meta-GGA, the kinetic-energy-density potential `tau`
/// against the core's kinetic energy density.
pub(super) fn core_force(
    setup: &Setup,
    integrals: &MolecularIntegrals,
    potential: &[f64],
    tau: Option<&[f64]>,
) -> Vec<f64> {
    let positions = integrals.geometry.positions();
    let dv = integrals.grid.index.dv();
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
    let mut force = vec![0.; 3 * positions.len()];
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
            let mn = ((c_center[d] - delta).floor() as isize).max(0) as usize;
            let mx = (c_center[d] + delta).ceil() as isize;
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
        for ix in min_idx[0]..=max_idx[0] {
            for iy in min_idx[1]..=max_idx[1] {
                let base = (ix * ny + iy) * nz;
                for iz in min_idx[2]..=max_idx[2] {
                    let k = base + iz;
                    let point = integrals.grid.point(k);
                    let delta: [f64; 3] = std::array::from_fn(|i| point[i] - center[i]);
                    let d = distance(delta, [0.; 3]);
                    if d == 0. || d > r_cut {
                        continue;
                    }
                    let (_, slope) = core_slope(&setup.species[s].xc_core, d);
                    let tau_slope =
                        tau.map_or(0., |_| core_slope(&setup.species[s].xc_core_tau, d).1);
                    let weight = potential[k] * slope + tau.map_or(0., |t| t[k]) * tau_slope;
                    if weight == 0. {
                        continue;
                    }
                    for axis in 0..3 {
                        force[3 * a + axis] -= dv * weight * delta[axis] / d;
                    }
                }
            }
        }
    }
    force
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scratch_of_a_piece_is_its_blocks_and_its_list() {
        // The pair integrals: the values, three axes of slopes and the transposed values that
        // each product forms, five blocks of `reached x 256` doubles, and the list.
        assert_eq!(pair_scratch(10).unwrap(), 5 * 10 * 256 * 8 + 10 * 16);
        // The force: two vectors of the `m` functions, and the list.
        assert_eq!(force_scratch(100, 10).unwrap(), 2 * 100 * 8 + 10 * 16);
        assert_eq!(pair_scratch(0).unwrap(), 0);
        assert!(matches!(pair_scratch(usize::MAX), Err(Error::Overflow)));
        assert!(matches!(force_scratch(usize::MAX, 1), Err(Error::Overflow)));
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
            pair_scratch(10).unwrap(),
            |ctx| PairScratch::new(ctx, reached()),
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
            force_scratch(100, 10).unwrap(),
            |ctx| ForceScratch::new(ctx, 100, reached()),
            |scratch| {
                assert_eq!(scratch.active.len(), 10);
                assert_eq!((scratch.phi.len(), scratch.half.len()), (100, 100));
            },
        );
    }
}
