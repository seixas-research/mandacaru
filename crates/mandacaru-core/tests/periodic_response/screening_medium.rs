//! The static polarizability of a mesh of Bloch states (`periodic::screening::medium`) against the
//! Adler-Wiser sum of the empty-lattice (free-electron) crystal, where every transition density is
//! a Kronecker delta and the sum can be written without the code under test.
//!
//! States `psi_{k+G1}(r) = exp(i (k + G1).r) / sqrt(Omega)` of every `G1` in a cube, on a grid whose
//! first node is not the origin, a Gamma-centered mesh, a mesh vector `q` pairing `k` with the
//! reduced `k + q`. The reference loops over band pairs by hand:
//!
//! ```text
//! chi_GG(q) = 1/(N Omega) sum_{k, G1, G2} g (f_a - f_b) / (e_a - e_b) (1 - p_a p_b)  [G2 = G1 + G + G0]
//! ```
//!
//! with `G0` the reciprocal vector that reduces `k + q`. Also the compressibility sum rule
//! `chi_00(q = 0) = -dn/dmu` and the constrained limits (all weight in the target subspace gives
//! `chi = 0`; no weight gives the full RPA). Also the cut of the vectors `within` (a cutoff on a
//! shell takes the whole shell; between shells the plain cut, in the same order).
use mandacaru_math::{storage::ComplexSamples, Context, SpatialGrid, C64};
use mandacaru_periodic::{
    screening::bloch::Bloch, screening::medium::within, screening::medium::Medium,
    spectrum::Smearing,
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use std::f64::consts::PI;

const SIDE: f64 = 8.;
const SHAPE: usize = 16;
const MESH: usize = 3;
const FERMI: f64 = 0.4;
const WIDTH: f64 = 0.05;

fn fermi(e: f64) -> f64 {
    1. / (1. + ((e - FERMI) / WIDTH).exp())
}
fn slope(e: f64) -> f64 {
    let f = fermi(e);
    -f * (1. - f) / WIDTH
}

struct Set {
    fractional: [f64; 3],
    /// Integer `G1` of each band.
    g1: Vec<[i64; 3]>,
    energies: Vec<f64>,
    target: Vec<f64>,
    samples: ComplexSamples,
}

fn reciprocal() -> Matrix3<f64> {
    Matrix3::identity() * (2. * PI / SIDE)
}

fn grid() -> SpatialGrid {
    let h = SIDE / SHAPE as f64;
    SpatialGrid::new(
        [SHAPE; 3],
        [0.37, -0.21, 0.55],
        [h, 0., 0., 0., h, 0., 0., 0., h],
        true,
    )
    .unwrap()
}

fn set(
    ctx: &Context,
    grid: &SpatialGrid,
    fractional: [f64; 3],
    target: &dyn Fn(f64) -> f64,
) -> Set {
    let k = reciprocal() * Vector3::from(fractional);
    let mut g1 = vec![];
    for x in -1i64..=1 {
        for y in -1i64..=1 {
            for z in -1i64..=1 {
                g1.push([x, y, z]);
            }
        }
    }
    let omega = SIDE.powi(3);
    let n = grid.index.points();
    let mut samples = Vec::with_capacity(g1.len() * n);
    let mut energies = vec![];
    let mut weights = vec![];
    for g in &g1 {
        let p = k + reciprocal() * Vector3::new(g[0] as f64, g[1] as f64, g[2] as f64);
        for x in 0..n {
            let r = grid.point(x);
            samples.push(C64::from_polar(
                omega.powf(-0.5),
                p[0] * r[0] + p[1] * r[1] + p[2] * r[2],
            ));
        }
        energies.push(0.5 * p.norm_squared());
        weights.push(target(0.5 * p.norm_squared()));
    }
    Set {
        fractional,
        g1,
        energies,
        target: weights,
        samples: ComplexSamples::Float64(ctx.copy_slice(&samples).unwrap()),
    }
}

fn bloch<'a>(s: &'a Set, points: usize) -> Bloch<'a> {
    Bloch {
        fractional: s.fractional,
        energies: &s.energies,
        target: s.target.clone(),
        samples: &s.samples,
        projections: None,
        points,
        components: 1,
    }
}

fn mesh_points() -> Vec<[usize; 3]> {
    (0..MESH * MESH * MESH)
        .map(|k| [k / (MESH * MESH), (k / MESH) % MESH, k % MESH])
        .collect()
}

fn medium<'a>(ctx: &'a Context, grid: &'a SpatialGrid, constrained: bool) -> Medium<'a> {
    Medium {
        ctx,
        grid,
        volume: SIDE.powi(3),
        fermi: FERMI,
        width: WIDTH,
        degeneracy: 2.,
        smearing: Smearing::FermiDirac,
        constrained,
        paw: None,
        workers: None,
    }
}

/// chi(q) of the mesh pairs `(k, k + q)` from the library, and the Adler-Wiser reference.
fn compare(
    q_cell: [usize; 3],
    target: &dyn Fn(f64) -> f64,
    constrained: bool,
) -> (f64, f64, usize) {
    let ctx = Context::new(Some(1), 1 << 29).unwrap();
    let grid = grid();
    let lattice = Matrix3::identity() * SIDE;
    let q = reciprocal()
        * Vector3::new(
            q_cell[0] as f64 / MESH as f64,
            q_cell[1] as f64 / MESH as f64,
            q_cell[2] as f64 / MESH as f64,
        );
    let g = within(&lattice, q.into(), 2.4);
    let points = mesh_points();
    // the states at every mesh point, indexed like `points`
    let sets: Vec<Set> = points
        .iter()
        .map(|p| {
            set(
                &ctx,
                &grid,
                [
                    p[0] as f64 / MESH as f64,
                    p[1] as f64 / MESH as f64,
                    p[2] as f64 / MESH as f64,
                ],
                target,
            )
        })
        .collect();
    let index = |p: [usize; 3]| (p[0] * MESH + p[1]) * MESH + p[2];
    let n = grid.index.points();
    let views: Vec<Bloch<'_>> = sets.iter().map(|s| bloch(s, n)).collect();
    let pairs: Vec<(&Bloch<'_>, &Bloch<'_>)> = points
        .iter()
        .enumerate()
        .map(|(k, p)| {
            let partner = [
                (p[0] + q_cell[0]) % MESH,
                (p[1] + q_cell[1]) % MESH,
                (p[2] + q_cell[2]) % MESH,
            ];
            (&views[k], &views[index(partner)])
        })
        .collect();
    let (chi, vectors) = medium(&ctx, &grid, constrained)
        .polarizability(q.into(), &g, &pairs, points.len())
        .unwrap();
    assert_eq!(vectors.len(), g.len());
    // the reference
    let omega = SIDE.powi(3);
    let mut miss = 0f64;
    let mut scale = 0f64;
    for (i, gi) in g.iter().enumerate() {
        let mut expected = 0.;
        for (k, p) in points.iter().enumerate() {
            let raw = [
                p[0] as i64 + q_cell[0] as i64,
                p[1] as i64 + q_cell[1] as i64,
                p[2] as i64 + q_cell[2] as i64,
            ];
            let reduced: [usize; 3] =
                std::array::from_fn(|a| raw[a].rem_euclid(MESH as i64) as usize);
            let g0: [i64; 3] =
                std::array::from_fn(|a| (raw[a] - reduced[a] as i64).div_euclid(MESH as i64));
            let (a_set, b_set) = (&sets[k], &sets[index(reduced)]);
            for (a, g1) in a_set.g1.iter().enumerate() {
                let want: [i64; 3] = std::array::from_fn(|c| g1[c] + gi[c] + g0[c]);
                let Some(b) = b_set.g1.iter().position(|g2| *g2 == want) else {
                    continue;
                };
                let (ea, eb) = (a_set.energies[a], b_set.energies[b]);
                let weight = if (ea - eb).abs() < 1e-9 {
                    2. * slope(0.5 * (ea + eb))
                } else {
                    2. * (fermi(ea) - fermi(eb)) / (ea - eb)
                };
                let factor = if constrained {
                    1. - a_set.target[a] * b_set.target[b]
                } else {
                    1.
                };
                expected += weight * factor;
            }
        }
        expected /= points.len() as f64 * omega;
        miss = miss.max((chi[(i, i)] - C64::new(expected, 0.)).norm());
        scale = scale.max(expected.abs());
        // chi is diagonal for plane waves
        for j in 0..g.len() {
            if i != j {
                assert!(
                    chi[(i, j)].norm() < 1e-13,
                    "off-diagonal chi {}",
                    chi[(i, j)].norm()
                );
            }
        }
    }
    (miss, scale, g.len())
}

#[test]
fn the_free_electron_polarizability_equals_the_adler_wiser_sum_at_every_mesh_vector() {
    for q in [[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 2]] {
        let (miss, scale, count) = compare(q, &|_| 0., false);
        println!("q = {q:?}: {count} vectors, largest |chi| {scale:.6e}, miss {miss:.2e}");
        assert!(
            scale > 1e-5,
            "the reference chi vanishes: the test checks nothing"
        );
        assert!(
            miss < 1e-12 * scale.max(1.),
            "q = {q:?}: miss {miss:e} of {scale:e}"
        );
    }
}

#[test]
fn constrained_rpa_removes_the_target_transitions_and_all_weight_in_the_target_gives_zero() {
    // an arbitrary smooth weight per energy: chi carries (1 - p_a p_b)
    let weight = |e: f64| 0.5 * (1. + (4. * e).sin());
    let (miss, scale, _) = compare([1, 0, 0], &weight, true);
    assert!(
        scale > 1e-5 && miss < 1e-12 * scale.max(1.),
        "miss {miss:e} of {scale:e}"
    );
    // the unconstrained sum of the same states is different
    let (miss_rpa, _, _) = compare([1, 0, 0], &weight, false);
    assert!(miss_rpa < 1e-12);
    // every state in the target subspace: nothing screens
    let ctx = Context::new(Some(1), 1 << 29).unwrap();
    let grid = grid();
    let sets: Vec<Set> = mesh_points()
        .iter()
        .map(|p| {
            set(
                &ctx,
                &grid,
                [
                    p[0] as f64 / MESH as f64,
                    p[1] as f64 / MESH as f64,
                    p[2] as f64 / MESH as f64,
                ],
                &|_| 1.,
            )
        })
        .collect();
    let n = grid.index.points();
    let views: Vec<Bloch<'_>> = sets.iter().map(|s| bloch(s, n)).collect();
    let pairs: Vec<_> = views.iter().map(|v| (v, v)).collect();
    let q = [0.; 3];
    let g = within(&(Matrix3::identity() * SIDE), q, 2.4);
    let (chi, _) = medium(&ctx, &grid, true)
        .polarizability(q, &g, &pairs, views.len())
        .unwrap();
    assert!(chi.norm() == 0., "chi = {}", chi.norm());
}

#[test]
fn the_static_response_at_q_zero_is_minus_the_compressibility() {
    // chi_00(0) = -dn/dmu = (g / N Omega) sum_k,G f'(e) with f' < 0, from the analytic slope
    let (miss, scale, _) = compare([0, 0, 0], &|_| 0., false);
    assert!(miss < 1e-12 * scale);
    let ctx = Context::new(Some(1), 1 << 29).unwrap();
    let grid = grid();
    let sets: Vec<Set> = mesh_points()
        .iter()
        .map(|p| {
            set(
                &ctx,
                &grid,
                [
                    p[0] as f64 / MESH as f64,
                    p[1] as f64 / MESH as f64,
                    p[2] as f64 / MESH as f64,
                ],
                &|_| 0.,
            )
        })
        .collect();
    let n = grid.index.points();
    let views: Vec<Bloch<'_>> = sets.iter().map(|s| bloch(s, n)).collect();
    let pairs: Vec<_> = views.iter().map(|v| (v, v)).collect();
    let g = [[0, 0, 0]];
    let (chi, _) = medium(&ctx, &grid, false)
        .polarizability([0.; 3], &g, &pairs, views.len())
        .unwrap();
    let compressibility: f64 = sets
        .iter()
        .flat_map(|s| s.energies.iter())
        .map(|e| -slope(*e))
        .sum::<f64>()
        * 2.
        / (sets.len() as f64 * SIDE.powi(3));
    println!(
        "chi_00(0) = {:.8e}, -dn/dmu = {:.8e}",
        chi[(0, 0)].re,
        -compressibility
    );
    assert!(compressibility > 1e-4);
    assert!((chi[(0, 0)].re + compressibility).abs() < 1e-12 * compressibility);
    let _: DMatrix<C64> = chi;
}

/// `chi(q)` of the free-electron mesh at `q_cell` on a context of `threads` workers.
fn chi_on(threads: usize, q_cell: [usize; 3]) -> DMatrix<C64> {
    let ctx = Context::new(Some(threads), 1 << 29).unwrap();
    let grid = grid();
    let q = reciprocal()
        * Vector3::new(
            q_cell[0] as f64 / MESH as f64,
            q_cell[1] as f64 / MESH as f64,
            q_cell[2] as f64 / MESH as f64,
        );
    let g = within(&(Matrix3::identity() * SIDE), q.into(), 2.4);
    let points = mesh_points();
    let weight = |e: f64| 0.5 * (1. + (4. * e).sin());
    let sets: Vec<Set> = points
        .iter()
        .map(|p| {
            set(
                &ctx,
                &grid,
                [
                    p[0] as f64 / MESH as f64,
                    p[1] as f64 / MESH as f64,
                    p[2] as f64 / MESH as f64,
                ],
                &weight,
            )
        })
        .collect();
    let n = grid.index.points();
    let views: Vec<Bloch<'_>> = sets.iter().map(|s| bloch(s, n)).collect();
    let pairs: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(k, p)| {
            let at = ((p[0] + q_cell[0]) % MESH * MESH + (p[1] + q_cell[1]) % MESH) * MESH
                + (p[2] + q_cell[2]) % MESH;
            (&views[k], &views[at])
        })
        .collect();
    medium(&ctx, &grid, true)
        .polarizability(q.into(), &g, &pairs, points.len())
        .unwrap()
        .0
}

#[test]
fn the_polarizability_is_bit_identical_for_one_two_and_four_workers() {
    let one = chi_on(1, [1, 1, 0]);
    assert!(one.norm() > 1e-3);
    for threads in [2, 4] {
        let many = chi_on(threads, [1, 1, 0]);
        let same = one
            .iter()
            .zip(many.iter())
            .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits());
        assert!(same, "{threads} workers changed chi");
    }
}

/// A cubic lattice turned off the axes, so that the vectors of one shell have lengths that differ
/// in the last bits and a plain `<=` cut can fall between them.
fn turned_cube() -> Matrix3<f64> {
    let turn = nalgebra::Rotation3::from_euler_angles(0.2, 0.1, 0.3);
    Matrix3::identity() * SIDE * turn.matrix()
}

/// The plane-wave set of a float32 cell (its geometry rounded once, the norms formed in float32)
/// is the float64 set: on a shell of a turned cell (vectors equal to the rounding of the cell), between
/// shells, and at a wave vector off the origin.
#[test]
fn the_float32_plane_wave_sets_are_the_float64_ones_on_and_between_shells() {
    let lattice = turned_cube();
    let narrow = lattice.map(|v| v as f32);
    let reciprocal = 2. * PI * lattice.try_inverse().unwrap().transpose();
    let length =
        |g: [i64; 3]| (reciprocal * Vector3::new(g[0] as f64, g[1] as f64, g[2] as f64)).norm();
    let shortest = length([1, 1, 0]);
    let between = 0.5 * (length([1, 0, 0]) + shortest);
    let q = (reciprocal * Vector3::new(0.25, -1. / 3., 0.)).into();
    let mut compared = 0;
    for (q, cutoff) in [
        ([0.; 3], shortest),
        ([0.; 3], between),
        ([0.; 3], 2.4),
        (q, 2.4),
        (q, between),
    ] {
        let wide = within(&lattice, q, cutoff);
        let low = within(&narrow, q.map(|v| v as f32), cutoff as f32);
        assert_eq!(wide, low, "q {q:?}, cutoff {cutoff}");
        compared += wide.len();
    }
    println!("float32 plane-wave sets equal the float64 ones ({compared} vectors over 5 cuts)");
}

#[test]
fn a_cutoff_on_a_shell_takes_the_whole_shell_and_one_between_shells_the_plain_cut() {
    let lattice = turned_cube();
    let reciprocal = 2. * PI * lattice.try_inverse().unwrap().transpose();
    let length =
        |g: [i64; 3]| (reciprocal * Vector3::new(g[0] as f64, g[1] as f64, g[2] as f64)).norm();
    // the twelve vectors of the shell |g|^2 = 2 and the six of |g|^2 = 1
    let mut shell = Vec::new();
    for x in -1i64..=1 {
        for y in -1i64..=1 {
            for z in -1i64..=1 {
                if x * x + y * y + z * z == 2 {
                    shell.push([x, y, z]);
                }
            }
        }
    }
    assert_eq!(shell.len(), 12);
    let lengths: Vec<f64> = shell.iter().map(|g| length(*g)).collect();
    let (shortest, longest) = lengths
        .iter()
        .fold((f64::INFINITY, 0f64), |(s, l), v| (s.min(*v), l.max(*v)));
    println!(
        "the shell's lengths differ by {:.2e} (relative)",
        (longest - shortest) / shortest
    );
    // the cutoff is the shortest vector of the shell: every other one is as long to rounding
    let on_shell = within(&lattice, [0.; 3], shortest);
    assert_eq!(on_shell.len(), 1 + 6 + 12, "{on_shell:?}");
    for g in &shell {
        assert!(on_shell.contains(g), "{g:?}");
        assert!(on_shell.contains(&g.map(|v| -v)), "{g:?}");
    }
    // between the shells of |g|^2 = 1 and 2 the cut is the plain one, in the same order
    let between = 0.5 * (length([1, 0, 0]) + shortest);
    let plain: Vec<[i64; 3]> = (-3i64..=3)
        .flat_map(|x| (-3i64..=3).flat_map(move |y| (-3i64..=3).map(move |z| [x, y, z])))
        .filter(|g| length(*g) <= between)
        .collect();
    assert_eq!(within(&lattice, [0.; 3], between), plain);
    assert_eq!(plain.len(), 1 + 6);
}

/// The polarizability and its Dyson solution at float32 against float64 on the free-electron
/// mesh: the states are the same numbers rounded once (energies, weights, samples), the Fermi level
/// and width are rounded once, and the largest differences, relative to the largest element, are
/// printed and bounded just above their measured values.
#[test]
fn the_float32_polarizability_and_dyson_solution_follow_the_float64_ones() {
    use mandacaru_math::storage::Precision;
    // Measured (2026-12-09): 1.5e-6, 3.0e-6, 4.2e-7.
    const POLARIZABILITY: f64 = 5e-6;
    const DYSON: f64 = 1e-5;
    let ctx = Context::new(Some(1), 1 << 29).unwrap();
    let grid = grid();
    let lattice = Matrix3::identity() * SIDE;
    let points = mesh_points();
    let n = grid.index.points();
    let index = |p: [usize; 3]| (p[0] * MESH + p[1]) * MESH + p[2];
    let target = |e: f64| 0.5 / (1. + (e - FERMI).exp());
    let sets: Vec<Set> = points
        .iter()
        .map(|p| {
            set(
                &ctx,
                &grid,
                std::array::from_fn(|a| p[a] as f64 / MESH as f64),
                &target,
            )
        })
        .collect();
    let energies: Vec<Vec<f32>> = sets
        .iter()
        .map(|s| s.energies.iter().map(|e| *e as f32).collect())
        .collect();
    let weights: Vec<Vec<f32>> = sets
        .iter()
        .map(|s| s.target.iter().map(|e| *e as f32).collect())
        .collect();
    let samples: Vec<ComplexSamples> = sets
        .iter()
        .map(|s| {
            let wide = s.samples.read(&ctx).unwrap();
            ComplexSamples::copy(&ctx, &wide, Precision::Float32).unwrap()
        })
        .collect();
    let narrow: Vec<Bloch<'_, f32>> = (0..sets.len())
        .map(|k| Bloch {
            fractional: sets[k].fractional,
            energies: &energies[k],
            target: weights[k].clone(),
            samples: &samples[k],
            projections: None,
            points: n,
            components: 1,
        })
        .collect();
    let wide: Vec<Bloch<'_>> = sets.iter().map(|s| bloch(s, n)).collect();
    let medium64 = medium(&ctx, &grid, true);
    let medium32 = Medium::<f32> {
        ctx: &ctx,
        grid: &grid,
        volume: SIDE.powi(3),
        fermi: FERMI,
        width: WIDTH,
        degeneracy: 2.,
        smearing: Smearing::FermiDirac,
        constrained: true,
        paw: None,
        workers: None,
    };
    let (mut worst_chi, mut worst_inverse, mut worst_correction) = (0f64, 0f64, 0f64);
    for q_cell in [[1, 0, 0], [2, 1, 2]] {
        let q = reciprocal() * Vector3::from(q_cell.map(|v| v as f64 / MESH as f64));
        let g = within(&lattice, q.into(), 2.4);
        let partner = |p: &[usize; 3]| index(std::array::from_fn(|a| (p[a] + q_cell[a]) % MESH));
        let pairs64: Vec<(&Bloch<'_>, &Bloch<'_>)> = points
            .iter()
            .enumerate()
            .map(|(k, p)| (&wide[k], &wide[partner(p)]))
            .collect();
        let pairs32: Vec<(&Bloch<'_, f32>, &Bloch<'_, f32>)> = points
            .iter()
            .enumerate()
            .map(|(k, p)| (&narrow[k], &narrow[partner(p)]))
            .collect();
        let (chi, vectors) = medium64
            .polarizability(q.into(), &g, &pairs64, points.len())
            .unwrap();
        let (chi32, vectors32) = medium32
            .polarizability(q.map(|v| v as f32).into(), &g, &pairs32, points.len())
            .unwrap();
        let scale = chi.iter().fold(0f64, |m, v| m.max(v.norm()));
        assert!(scale > 1e-5, "the reference chi vanishes");
        let miss = chi.iter().zip(chi32.iter()).fold(0f64, |m, (a, b)| {
            m.max((a - C64::new(f64::from(b.re), f64::from(b.im))).norm())
        });
        worst_chi = worst_chi.max(miss / scale);
        let exact = mandacaru_periodic::screening::dyson(&ctx, &chi, &vectors).unwrap();
        let low = mandacaru_periodic::screening::dyson(&ctx, &chi32, &vectors32).unwrap();
        let distance = |a: &DMatrix<C64>, b: &DMatrix<num_complex::Complex<f32>>| {
            let top = a.iter().fold(0f64, |m, v| m.max(v.norm()));
            a.iter().zip(b.iter()).fold(0f64, |m, (x, y)| {
                m.max((x - C64::new(f64::from(y.re), f64::from(y.im))).norm())
            }) / top
        };
        worst_inverse =
            worst_inverse.max(distance(&exact.inverse_dielectric, &low.inverse_dielectric));
        worst_correction = worst_correction.max(distance(&exact.correction, &low.correction));
    }
    println!(
        "FLOAT32 screening: polarizability {worst_chi:.3e} relative, eps^-1 {worst_inverse:.3e}, \
         eps^-1 - 1 weighted {worst_correction:.3e}"
    );
    assert!(worst_chi < POLARIZABILITY, "chi differs by {worst_chi:e}");
    assert!(worst_inverse < DYSON && worst_correction < DYSON);
}

/// The weight of a transition between near-degenerate states at float32 against float64 (the same
/// energies, rounded once): below the degenerate threshold (`1024` float32 roundings, about
/// 1.2e-4 Hartree) the float32 weight is the slope at the midpoint, above it the difference
/// quotient of the occupations. The relative difference is printed per gap, with the float64
/// quotient (exact at any gap) as the reference, and bounded just above its measured value.
#[test]
fn the_float32_weight_of_a_near_degenerate_pair_stays_close_to_the_difference_quotient() {
    use mandacaru_periodic::screening::{Options, Polarizability, State};
    let ctx = Context::new(Some(1), 1 << 26).unwrap();
    let options = || Options {
        cell_volume: SIDE.powi(3),
        kpoints: 1,
        fermi: FERMI,
        width: WIDTH,
        degeneracy: 2.,
        smearing: Smearing::FermiDirac,
        constrained: false,
    };
    let wide = Polarizability::<f64>::new(&ctx, 1, options()).unwrap();
    let narrow = Polarizability::<f32>::new(&ctx, 1, options()).unwrap();
    let mut worst_below = 0f64;
    let mut worst_above = 0f64;
    for base in [FERMI - 0.05, FERMI, FERMI + 0.03] {
        for gap in [1e-7, 1e-6, 1e-5, 5e-5, 1e-4, 1.3e-4, 3e-4, 1e-3, 1e-2] {
            let first = (base as f32, 0f32);
            let second = ((base + gap) as f32, 0f32);
            let (e1, e2) = (f64::from(first.0), f64::from(second.0));
            let state = |e: f64| State {
                energy: e,
                target: 0.,
            };
            let exact = wide.transition_weight(state(e1), state(e2)).unwrap();
            let low = narrow
                .transition_weight(
                    State {
                        energy: first.0,
                        target: first.1,
                    },
                    State {
                        energy: second.0,
                        target: second.1,
                    },
                )
                .unwrap();
            let relative = (f64::from(low) - exact).abs() / exact.abs();
            println!(
                "FLOAT32 near-degenerate pair at {base:.3}, gap {gap:.1e}: relative {relative:.3e}"
            );
            if gap < 1.2e-4 {
                worst_below = worst_below.max(relative);
            } else {
                worst_above = worst_above.max(relative);
            }
        }
    }
    println!(
        "FLOAT32 near-degenerate weight: below the threshold {worst_below:.3e}, above {worst_above:.3e}"
    );
    // Measured (2026-12-09, width 0.05 Ha): 1.6e-7 below the threshold (the midpoint slope is
    // second order in the gap), 4.2e-5 above it, just past the threshold, where the float32
    // occupations' rounding is divided by the gap (1e-3 Ha: 3e-6; 1e-2 Ha: 5e-7).
    assert!(worst_below < 1e-6 && worst_above < 1e-4);
}

/// The bare Coulomb kernel `v(q + G)` of every truncation is formed in the scalar of the wave
/// vector: float32 follows float64 to its rounding, and the vanishing vector gives the same limit.
#[test]
fn the_float32_coulomb_kernel_follows_float64_for_every_truncation() {
    use mandacaru_periodic::screening::interaction::{coulomb_kernel, CoulombTruncation};
    let cases = [
        CoulombTruncation::None,
        CoulombTruncation::Slab2D {
            axis: 2,
            thickness: 12.,
        },
        CoulombTruncation::Spherical0D { radius: 9. },
    ];
    let vectors = [
        [0.31, -0.22, 0.17],
        [1.4, 0.2, -2.3],
        [0.05, 0.0, 0.4],
        [0., 0., 0.],
    ];
    for truncation in cases {
        for v in vectors {
            let wide: f64 = coulomb_kernel(v, truncation);
            let narrow: f32 = coulomb_kernel(v.map(|x| x as f32), truncation);
            assert!(
                (wide - f64::from(narrow)).abs() <= 2e-5 * wide.abs().max(1.),
                "{truncation:?} at {v:?}: {wide} vs {narrow}"
            );
        }
    }
}
