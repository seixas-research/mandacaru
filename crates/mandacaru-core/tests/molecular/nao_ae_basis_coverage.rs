//! Coverage of the default `NAO-AE` basis across the periodic table: one element per block at
//! every basis size, with and without the scalar-relativistic reference atom. A sweep of every
//! element from hydrogen to radon (516 builds) found no failure; these tests keep one element
//! of each block (the sweep is the example `nao_ae_sweep` of `mandacaru-basis`).
use mandacaru_basis::radial::Table;
use mandacaru_math::Context;
use std::sync::Arc;

type Built = Vec<(usize, Arc<Table>)>;

/// `(n_zeta, n_polarization)` of the named sizes.
const SZ: (u8, u8) = (1, 0);
const DZP: (u8, u8) = (2, 1);
const TZ2P: (u8, u8) = (3, 2);
const QZ2P: (u8, u8) = (4, 2);
const SIZES: [(u8, u8); 11] = [
    (1, 0),
    (1, 1),
    (2, 0),
    (2, 1),
    (2, 2),
    (3, 0),
    (3, 1),
    (3, 2),
    (4, 0),
    (4, 1),
    (4, 2),
];

fn build(ctx: &Context, z: u8, size: (u8, u8), relativity: &str) -> Built {
    let spec = serde_json::json!({
        "name": "NAO-AE", "n_zeta": size.0, "n_polarization": size.1, "onset": 5.669, "width": 1.889, "wall_radius": 7.558,
        "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
        "tail_norm": 1e-4, "integration_level": 1, "relativity": relativity, "extra": null
    });
    mandacaru_basis::nao_ae::build(ctx, z, &spec).unwrap()
}

/// Every function of a channel is orthonormal to the others of its `l`, vanishes at the wall
/// and has a finite energy: the three-pass Gram-Schmidt left no dependent or damaged function.
fn check_channels(z: u8, built: &Built) {
    for (i, (la, a)) in built.iter().enumerate() {
        assert!(a.energy.is_finite(), "{z}");
        assert!(
            (a.radius() - 7.558).abs() < 1e-9,
            "{z}: wall {}",
            a.radius()
        );
        for (lb, b) in built.iter().skip(i) {
            if la != lb {
                continue;
            }
            let h = a.step;
            let overlap: f64 = a
                .values
                .as_slice()
                .iter()
                .zip(b.values.as_slice())
                .enumerate()
                .map(|(k, (x, y))| {
                    // The generator's trapezoid rule: the first node (r = h) carries half weight.
                    x * y * ((k as f64) * h).powi(2) * if k == 1 { 0.5 } else { 1. }
                })
                .sum::<f64>()
                * h;
            let want = if std::ptr::eq(a.as_ref(), b.as_ref()) {
                1.
            } else {
                0.
            };
            assert!(
                (overlap - want).abs() < 1e-5,
                "{z} l={la}: overlap {overlap}"
            );
        }
    }
}

fn counts(built: &Built) -> [usize; 5] {
    let mut c = [0usize; 5];
    for (l, _) in built {
        c[(*l).min(4)] += 1;
    }
    c
}

/// One element: the minimal basis is the atom's occupied shells, every added zeta or
/// polarization shell adds functions, the 1s level is near the hydrogenic `-Z^2/2` and the
/// scalar-relativistic one lies below the plain one.
fn element(z: u8, minimal: usize, sizes: &[(u8, u8)], scalar_sizes: &[(u8, u8)]) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut counts_of = std::collections::BTreeMap::new();
    for &size in sizes {
        let plain = build(&ctx, z, size, "none");
        check_channels(z, &plain);
        if size == SZ {
            assert_eq!(plain.len(), minimal, "{z}: minimal basis");
        }
        for smaller in [(size.0 - 1, size.1), (size.0, size.1.wrapping_sub(1))] {
            if let Some(&n) = counts_of.get(&smaller) {
                assert!(
                    plain.len() > n,
                    "{z}: {size:?} adds functions to {smaller:?}"
                );
            }
        }
        counts_of.insert(size, plain.len());
        let lowest = |b: &Built| {
            b.iter()
                .map(|(_, t)| t.energy)
                .fold(f64::INFINITY, f64::min)
        };
        let zf = z as f64;
        assert!(
            lowest(&plain) < -0.3 * zf * zf,
            "{z}: 1s {}",
            lowest(&plain)
        );
        assert!(
            lowest(&plain) > -0.5 * zf * zf,
            "{z}: 1s {}",
            lowest(&plain)
        );
        if scalar_sizes.contains(&size) {
            let scalar = build(&ctx, z, size, "scalar");
            assert_eq!(counts(&scalar), counts(&plain), "{z}: scalar channels");
            check_channels(z, &scalar);
            assert!(
                lowest(&scalar) < lowest(&plain),
                "{z}: scalar 1s lies below"
            );
        }
    }
}

#[test]
fn the_s_block_element_sodium_builds_at_every_size_and_relativity() {
    element(11, 4, &SIZES, &[SZ, DZP, TZ2P]);
}

#[test]
fn the_p_block_element_silicon_builds_at_every_size_and_relativity() {
    element(14, 5, &SIZES, &[SZ, DZP, TZ2P]);
}

#[test]
fn the_d_block_element_iron_builds_at_every_size_and_relativity() {
    element(26, 7, &SIZES, &[SZ, DZP, TZ2P]);
}

#[test]
fn the_f_block_element_cerium_builds_at_every_size_and_relativity() {
    // The table of a heavy atom has `Z h <= 0.05` (29000 points for cerium) and a scalar-
    // relativistic reference atom of Z > 50 takes several seconds: three sizes, the top one
    // scalar.
    element(58, 13, &[SZ, DZP, QZ2P], &[QZ2P]);
}

#[test]
fn the_heavy_d_block_element_mercury_builds_with_g_and_h_functions() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let plain = build(&ctx, 80, DZP, "none");
    check_channels(80, &plain);
    // 4f is valence-like for mercury: DZP carries a g polarization shell.
    assert!(counts(&plain)[4] >= 1);
    let scalar = build(&ctx, 80, DZP, "scalar");
    assert_eq!(counts(&scalar), counts(&plain));
    let lowest = |b: &Built| {
        b.iter()
            .map(|(_, t)| t.energy)
            .fold(f64::INFINITY, f64::min)
    };
    assert!(lowest(&scalar) < lowest(&plain));
}

/// The mean radius `<r>` (Bohr) of the most extended function of angular momentum `l`.
fn outermost_radius(built: &Built, l: usize) -> f64 {
    built
        .iter()
        .filter(|(m, _)| *m == l)
        .map(|(_, t)| {
            let h = t.step;
            let (mut num, mut den) = (0., 0.);
            for (k, v) in t.values.as_slice().iter().enumerate().skip(1) {
                let r = k as f64 * h;
                num += v * v * r.powi(3);
                den += v * v * r * r;
            }
            num / den
        })
        .fold(0., f64::max)
}

#[test]
fn bromine_has_a_valence_d_and_copper_a_valence_p_polarization_function_at_dzp() {
    // The 3d shell of bromine and of copper makes `l_max` 2, but the valence of bromine is 4p and
    // that of copper 4s: their polarization functions are a d and a p function at the radius of
    // the outermost shell (without them Br2 was 0.09 A too long at the PBE level and the metals
    // had no p function beyond the core).
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let bromine = build(&ctx, 35, DZP, "none");
    let d = outermost_radius(&bromine, 2);
    assert!(d > 2.0, "{d}");
    let copper = build(&ctx, 29, DZP, "none");
    let p = outermost_radius(&copper, 1);
    assert!(p > 2.0, "{p}");
    // The SZ basis is the atom: its d shell of bromine is the compact 3d one.
    let minimal = build(&ctx, 35, SZ, "none");
    assert!(outermost_radius(&minimal, 2) < 1.5);
}

#[test]
fn the_valence_tail_keeps_the_wall_off_the_diffuse_valence_shell_of_lithium() {
    // The default onset (3 A) lifts the 2s level of lithium by 29 mHa; `valence_tail` moves the
    // wall out to where the free 2s shell holds 1 % of its charge, and the level is within 5 mHa
    // of the free atom's. Without the key the table is the old one.
    use mandacaru_models::atom::{self, AtomOptions};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let options = AtomOptions {
        points: 4000,
        r_max: 25.,
        max_iterations: 200,
        tolerance: 1e-8,
        mixing: 0.3,
    };
    let free = atom::solve_converged(&ctx, 3, &options, "lda", None, None).unwrap();
    let level = |tail: Option<f64>| {
        let spec = serde_json::json!({
            "name": "NAO-AE", "n_zeta": 1, "n_polarization": 0, "onset": 5.669, "width": 1.889, "wall_radius": 7.558,
            "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
            "tail_norm": 1e-4, "integration_level": 1, "relativity": "none", "extra": null,
            "valence_tail": tail
        });
        let built = mandacaru_basis::nao_ae::build(&ctx, 3, &spec).unwrap();
        built
            .iter()
            .map(|(_, t)| t.energy)
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let valence = free.eigenvalues[1];
    let squeezed = level(None) - valence;
    let freed = level(Some(0.01)) - valence;
    assert!(squeezed > 0.02, "{squeezed}");
    assert!((0. ..0.005).contains(&freed), "{freed}");
}

/// The Vosko-Wilk-Nusair (Ceperley-Alder fit) correlation energy per electron, paramagnetic, in
/// Hartree.
fn vwn(rs: f64) -> f64 {
    let (a, x0, b, c) = (0.0310907, -0.10498, 3.72744, 12.9352);
    let x = rs.sqrt();
    let cap_x = x * x + b * x + c;
    let cap_x0 = x0 * x0 + b * x0 + c;
    let q = (4. * c - b * b).sqrt();
    let atan = (q / (2. * x + b)).atan();
    let dx = x - x0;
    a * ((x * x / cap_x).ln() + 2. * b / q * atan
        - b * x0 / cap_x0 * ((dx * dx / cap_x).ln() + 2. * (b + 2. * x0) / q * atan))
}

/// The free-atom LDA total energy of the converged radial solver at the default grid, with the
/// solver's Perdew-Zunger correlation replaced by Vosko-Wilk-Nusair's (first order in the
/// functional difference), in Hartree.
fn vwn_total_energy(ctx: &Context, z: u8, points: usize, config: &[(usize, usize, f64)]) -> f64 {
    use mandacaru_models::{
        atom::{self, AtomOptions},
        spherical,
    };
    let options = AtomOptions {
        points,
        r_max: 25.,
        max_iterations: 300,
        tolerance: 1e-8,
        mixing: 0.3,
    };
    let atom = atom::solve_converged(ctx, z, &options, "lda", Some(config), None).unwrap();
    let r = atom.r.as_slice();
    let rho: Vec<f64> = atom.density.as_slice().iter().map(|d| d.max(0.)).collect();
    let xc = spherical::exchange_correlation(ctx, r, &rho, "lda", false).unwrap();
    let pi = std::f64::consts::PI;
    let mut delta = 0.;
    for i in 0..r.len() {
        let d = rho[i].max(1e-300);
        let rs = (3. / (4. * pi * d)).cbrt();
        let ex = -0.75 * (3. / pi).cbrt() * d.cbrt();
        let weight = if i == r.len() - 1 { 0.5 } else { 1. };
        delta += weight
            * r[0]
            * 4.
            * pi
            * r[i]
            * r[i]
            * d
            * (vwn(rs) - (xc.per_particle.as_slice()[i] - ex));
    }
    atom.energy + delta
}

#[test]
fn the_free_atom_lda_energy_matches_the_nist_reference_data_at_the_default_grid() {
    // NIST atomic reference data for electronic structure calculations (Kotochigova, Levine,
    // Shirley, Johnson, Phys. Rev. A 55, 191 (1997); nist.gov, the "LDA" column: nonrelativistic,
    // non-spin-polarized, point nucleus, Vosko-Wilk-Nusair), read from the downloaded pages.
    // The solver is within 0.15 mHa for H-Kr; the uniform grid it replaced was 0.1 Ha high for
    // neon at this grid.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let core2 = [(1, 0, 2.), (2, 0, 2.), (2, 1, 6.)];
    let argon: Vec<(usize, usize, f64)> = core2
        .iter()
        .copied()
        .chain([(3, 0, 2.), (3, 1, 6.)])
        .collect();
    let copper: Vec<(usize, usize, f64)> = argon
        .iter()
        .copied()
        .chain([(3, 2, 10.), (4, 0, 1.)])
        .collect();
    let cases: [(u8, Vec<(usize, usize, f64)>, f64); 5] = [
        (1, vec![(1, 0, 1.)], -0.445671),
        (2, vec![(1, 0, 2.)], -2.834836),
        (10, core2.to_vec(), -128.233481),
        (18, argon, -525.946195),
        (29, copper, -1637.785861),
    ];
    for (z, config, nist) in cases {
        let points = 4000usize.max((z as f64 * 25. / 0.1).ceil() as usize);
        let energy = vwn_total_energy(&ctx, z, points, &config);
        assert!(
            (energy - nist).abs() < 2e-4,
            "Z={z}: {energy} against {nist}"
        );
    }
}

#[test]
fn the_reference_atom_total_energy_is_converged_at_the_default_grid() {
    // Neon at 4000 and 16000 points: the uniform grid gave -128.132 and -128.221 Ha (an h^2
    // error from the 1s cusp); the mapped grid gives the same energy to 0.1 mHa.
    use mandacaru_models::atom::{self, AtomOptions};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let energy = |points: usize| {
        let options = AtomOptions {
            points,
            r_max: 25.,
            max_iterations: 200,
            tolerance: 1e-8,
            mixing: 0.3,
        };
        atom::solve_converged(&ctx, 10, &options, "lda", None, None)
            .unwrap()
            .energy
    };
    let (coarse, fine) = (energy(4000), energy(16000));
    assert!((coarse - fine).abs() < 1e-4, "{coarse} {fine}");
    assert!((fine + 128.2274).abs() < 1e-3, "{fine}");
}

#[test]
fn the_free_zinc_atom_in_the_basis_has_the_total_energy_of_the_radial_solver() {
    // Zinc (Z h = 0.19 at the old 4000 points) was 0.16 Ha above its radial energy: the table of
    // an s function took its nuclear value from a straight line through a cusp, and the grid
    // resolved the 1s core with too few steps. The SZ basis is the atom's own shells, so the
    // SCF in it must reproduce the radial atom (same Perdew-Zunger functional) to the quadrature
    // error of integration level 1.
    use mandacaru_math::{Geometry, LengthUnit, SpatialGrid};
    use mandacaru_models::atom::{self, AtomOptions};
    use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let spec = serde_json::json!({
        "name": "NAO-AE", "n_zeta": 1, "n_polarization": 0, "onset": 15.12, "width": 1.889, "wall_radius": 17.0,
        "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
        "tail_norm": 1e-4, "integration_level": 1, "relativity": "none", "extra": null
    })
    .to_string();
    let c = 12.;
    let geometry = Geometry::new(
        vec![30],
        vec![[c, c, c]],
        [[2. * c, 0., 0.], [0., 2. * c, 0.], [0., 0., 2. * c]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, &spec, "spectral", None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-8,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham("lda", [15, 15], false, &options)
        .unwrap();
    assert!(state.converged);
    let energy = state.electronic_energy + integrals.nuclear;
    let atom_options = AtomOptions {
        points: 7500,
        r_max: 25.,
        max_iterations: 300,
        tolerance: 1e-8,
        mixing: 0.3,
    };
    let radial = atom::solve_converged(&ctx, 30, &atom_options, "lda", None, None)
        .unwrap()
        .energy;
    // The wall of the default onset (3 A) lifts the 4s of zinc by a few milliHartree, so the
    // comparison is made with the wall far out (8 A): what is left is the radial rule of level 1.
    assert!((energy - radial).abs() < 1e-3, "{energy} against {radial}");
}

#[test]
fn the_converged_reference_atom_with_a_gradient_or_meta_functional_is_converged_and_below_lda() {
    // The generalized-gradient and meta functionals run on the nodes of the mapped grid too (on
    // the uniform recipe grid of the 1s cusp zinc was 59 mHa (PBE) and 78 mHa (r2SCAN) off at
    // 4000 points, h^2). Neon and zinc at 2000 and 8000 points agree to 0.5 mHa, and gradient
    // corrections and the meta functional lower the total energy below the local density's.
    use mandacaru_models::atom::{self, AtomOptions};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let energy = |z: u8, points: usize, functional: &str| {
        let options = AtomOptions {
            points,
            r_max: 25.,
            max_iterations: 300,
            tolerance: 1e-8,
            mixing: 0.3,
        };
        let atom = atom::solve_converged(&ctx, z, &options, functional, None, None).unwrap();
        assert!(atom.converged, "{z} {functional} {points}");
        atom.energy
    };
    for z in [10, 30] {
        let lda = energy(z, 2000, "lda");
        for functional in ["pbe", "r2scan"] {
            let (coarse, fine) = (energy(z, 2000, functional), energy(z, 8000, functional));
            assert!(
                (coarse - fine).abs() < 5e-4,
                "{z} {functional}: {coarse} {fine}"
            );
            assert!(fine < lda - 0.3, "{z} {functional}: {fine} against {lda}");
        }
    }
}

/// The total energy (Ha) of the closed-shell free atom `z` in a box, in a DZP basis at integration
/// level 1 built with the given wall onset (Bohr), `valence_tail` and reference functional, and
/// the radial energy of the atom of `xc` on its mapped grid.
fn basis_and_radial_atom(
    ctx: &Context,
    z: u8,
    xc: &str,
    (onset, tail): (f64, f64),
    reference: &str,
) -> (f64, f64) {
    use mandacaru_math::{Geometry, LengthUnit, SpatialGrid};
    use mandacaru_models::atom::{self, AtomOptions};
    use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
    let (on, width, end) = mandacaru_basis::nao_ae::wall_radii(onset * 0.529177210544, 1.0);
    let spec = serde_json::json!({
        "name": "NAO-AE", "n_zeta": 2, "n_polarization": 1, "onset": on, "width": width, "wall_radius": end,
        "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
        "tail_norm": 1e-4, "integration_level": 1, "relativity": "none", "extra": null,
        "valence_tail": tail, "reference_functional": reference
    })
    .to_string();
    let c = 12.;
    let geometry = Geometry::new(
        vec![z],
        vec![[c, c, c]],
        [[2. * c, 0., 0.], [0., 2. * c, 0.], [0., 0., 2. * c]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-8,
        ..Default::default()
    };
    let half = z as usize / 2;
    let state = integrals
        .kohn_sham(xc, [half, half], false, &options)
        .unwrap();
    assert!(state.converged);
    let atom_options = AtomOptions {
        points: 7500,
        r_max: 25.,
        max_iterations: 300,
        tolerance: 1e-8,
        mixing: 0.3,
    };
    let radial = atom::solve_converged(ctx, z, &atom_options, xc, None, None)
        .unwrap()
        .energy;
    (state.electronic_energy + integrals.nuclear, radial)
}

#[test]
fn a_gradient_functional_in_the_basis_of_its_own_reference_atom_is_within_a_milli_hartree_of_the_radial_atom(
) {
    // Measured (neon, zinc; DZP, level 1, wall at 15.1 Bohr): the basis of the local-density
    // atom sits 2.9 and 6.0 mHa above the radial PBE atom, that of the PBE atom 0.4 and 0.8 mHa.
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    for z in [10u8, 30] {
        let (lda_basis, radial) = basis_and_radial_atom(&ctx, z, "pbe", (15.12, 0.01), "lda");
        let (pbe_basis, _) = basis_and_radial_atom(&ctx, z, "pbe", (15.12, 0.01), "pbe");
        println!(
            "{z}: local-density reference {lda_basis} pbe reference {pbe_basis} radial {radial}"
        );
        assert!(
            pbe_basis - radial > -1e-4 && pbe_basis - radial < 1.2e-3,
            "{z}: {pbe_basis} {radial}"
        );
        assert!(lda_basis - radial > 2e-3, "{z}: {lda_basis} {radial}");
    }
}

#[test]
fn the_default_wall_costs_the_free_zinc_atom_a_few_milli_hartree_and_neon_none() {
    // The default wall (onset 3 A, valence_tail 0.01) holds back the 4s tail of zinc: the atom is
    // 2.7 mHa above the radial one (2.2 of them from the wall, against a wall at 8 A) and neon,
    // whose 2p lies well inside, 0.2 mHa. The wall only raises the energy.
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    for (z, bound) in [(10u8, 5e-4), (30, 3.5e-3)] {
        let (near, radial) = basis_and_radial_atom(&ctx, z, "lda", (5.669, 0.01), "lda");
        println!("{z}: default wall {near} radial {radial}");
        assert!(
            near - radial > -2e-4 && near - radial < bound,
            "{z}: {near} {radial}"
        );
    }
}
