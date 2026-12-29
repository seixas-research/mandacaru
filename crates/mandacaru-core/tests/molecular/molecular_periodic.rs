//! The Born-von Karman supercell Hamiltonian (`molecular::periodic`): commensurate grid,
//! image-summed orbitals, lattice-summed electrostatics and the unfolding onto the primitive cell.
use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, C64};
use mandacaru_molecular::{
    periodic::madelung_constant, periodic::mean_field_bands, periodic::Supercell,
    MolecularIntegrals, ScfOptions,
};
use nalgebra::DMatrix;

const BOHR: f64 = 0.529177210903;

/// One H per primitive cell, `a` Angstrom along x, 6 Angstrom of vacuum transversely.
fn chain(a: f64) -> Geometry {
    Geometry::new(
        vec![1],
        vec![[0.; 3]],
        [[a, 0., 0.], [0., 6., 0.], [0., 0., 6.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap()
}

fn supercell(ctx: &Context, primitive: &Geometry, mesh: [usize; 3], h: f64) -> MolecularIntegrals {
    MolecularIntegrals::supercell(
        ctx,
        primitive,
        mesh,
        crate::basis_specs::GTO_MINIMAL,
        h / BOHR,
        None,
    )
    .unwrap()
}

#[test]
fn the_madelung_constant_of_the_simple_cubic_lattice_is_the_tabulated_one() {
    // v_M = -alpha / L with alpha = 2.837297479 for a unit charge in a neutralizing background.
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    for length in [3.0, 7.5] {
        let cell = [[length, 0., 0.], [0., length, 0.], [0., 0., length]];
        let v = madelung_constant(&ctx, &cell).unwrap();
        assert!((v * length + 2.837297479).abs() < 1e-8, "{v}");
    }
}

#[test]
fn the_supercell_is_cell_major_and_its_grid_is_commensurate() {
    let primitive = chain(2.0);
    let (supercell, geometry) = Supercell::new(&primitive, [3, 1, 1]).unwrap();
    assert_eq!(supercell.cells, vec![[0, 0, 0], [1, 0, 0], [2, 0, 0]]);
    let grid = supercell.grid(&geometry, 0.35 / BOHR).unwrap();
    // round(2.0 / 0.35) = 6 nodes per primitive cell.
    assert_eq!(grid.index.shape()[0], 18);
    assert!(grid.periodic);
    let k = supercell.kpoints();
    assert_eq!(k.len(), 3);
    assert!((k[1][0] - 1. / 3.).abs() < 1e-15 && (k[2][0] + 1. / 3.).abs() < 1e-15);
    // Refusals: no periodic axis, a mesh along a vacuum axis.
    let molecule = Geometry::new(
        vec![1],
        vec![[0.; 3]],
        [[2., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    assert!(Supercell::new(&molecule, [1, 1, 1]).is_err());
    assert!(Supercell::new(&primitive, [2, 2, 1]).is_err());
}

#[test]
fn the_hamiltonian_keeps_the_primitive_translation() {
    // Orbital samples, one-body matrix and Coulomb integrals are invariant under one primitive
    // translation: the grid is commensurate and the images are summed.
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let integrals = supercell(&ctx, &chain(2.0), [2, 1, 1], 0.35);
    let m = integrals.m();
    assert_eq!(m, 2);
    let shape = integrals.grid.index.shape();
    let g = integrals.grid.index.points();
    let shift = shape[0] / 2;
    let mut row0 = vec![0.; g];
    let mut row1 = vec![0.; g];
    integrals.samples.widen_range(0, &mut row0).unwrap();
    integrals.samples.widen_range(g, &mut row1).unwrap();
    let plane = shape[1] * shape[2];
    let mut spread = 0f64;
    for k in 0..g {
        let moved = (k + shift * plane) % g;
        spread = spread.max((row0[k] - row1[moved]).abs());
    }
    assert!(spread < 1e-13, "image-summed samples differ by {spread:e}");
    let one = integrals.one.as_slice();
    assert!(
        (one[0] - one[3]).abs() < 1e-12,
        "on-site spread {:e}",
        one[0] - one[3]
    );
    let eri = integrals.eri().unwrap();
    let swap = [1, 0];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    let a = eri.value(p, q, r, s);
                    let b = eri.value(swap[p], swap[q], swap[r], swap[s]);
                    assert!(
                        (a - b).abs() < 1e-10,
                        "ERI translation {p}{q}{r}{s}: {a} {b}"
                    );
                }
            }
        }
    }
    // The constant holds the Madelung term for the neutral cell. A charged cell is legal: its
    // electron count follows the charge, and its constant moves by half a Madelung term per
    // electron added or removed (the neutralizing background of a charged supercell).
    let v = madelung_constant(&ctx, integrals.geometry.cell()).unwrap();
    assert!((integrals.madelung - 0.5 * 2. * v).abs() < 1e-14);
    assert_eq!(integrals.particles(0, 0., None).unwrap(), [1, 1]);
    assert_eq!(integrals.particles(1, 0., None).unwrap(), [1, 0]);
    assert_eq!(integrals.nuclear_for(2), integrals.nuclear);
    assert!((integrals.nuclear_for(1) - (integrals.nuclear - 0.5 * v)).abs() < 1e-14);
    assert!((integrals.nuclear_for(3) - (integrals.nuclear + 0.5 * v)).abs() < 1e-14);
}

#[test]
fn a_two_cell_mesh_is_the_one_cell_problem_of_the_doubled_cell() {
    // mesh (2,1,1) of a = 2 A and mesh (1,1,1) of a = 4 A with two atoms are the same crystal on
    // the same grid (0.25 A divides both cells), so their RHF energies agree to round-off.
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let mesh = supercell(&ctx, &chain(2.0), [2, 1, 1], 0.25);
    let doubled = Geometry::new(
        vec![1, 1],
        vec![[0.; 3], [2.0, 0., 0.]],
        [[4.0, 0., 0.], [0., 6., 0.], [0., 0., 6.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let single = supercell(&ctx, &doubled, [1, 1, 1], 0.25);
    assert_eq!(mesh.grid.index.shape(), single.grid.index.shape());
    // The MP2 shift is v_M of the supercell's lattice: the doubled cell's, as the energy's constant.
    let v = mesh.exchange_madelung().unwrap();
    assert!((v - single.exchange_madelung().unwrap()).abs() < 1e-12);
    assert!(
        (v - 2. * mesh.madelung / mesh.neutral_electrons() as f64).abs() < 1e-12,
        "{v}"
    );
    let options = ScfOptions::default();
    let a = mesh.mean_field("rhf", [1, 1], &options).unwrap();
    let b = single.mean_field("rhf", [1, 1], &options).unwrap();
    let ea = a.electronic_energy + mesh.nuclear;
    let eb = b.electronic_energy + single.nuclear;
    assert!((ea - eb).abs() < 1e-9, "{ea} {eb}");
}

#[test]
fn unfolded_bands_at_the_mesh_points_are_the_supercell_spectrum() {
    // Born-von Karman identity: the supercell RHF eigenvalues are the union of the unfolded
    // bands over the mesh points. An H2 chain is a closed-shell insulator, so the restricted
    // reference keeps the translation symmetry.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let primitive = Geometry::new(
        vec![1, 1],
        vec![[0.; 3], [0.74, 0., 0.]],
        [[2.0, 0., 0.], [0., 6., 0.], [0., 0., 6.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let integrals = MolecularIntegrals::supercell(
        &ctx,
        &primitive,
        [3, 1, 1],
        crate::basis_specs::GTO_SPLIT,
        0.4 / BOHR,
        None,
    )
    .unwrap();
    // A tight SCF: the reference's translation symmetry is only as good as its convergence.
    let options = ScfOptions {
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let reference = integrals.mean_field("rhf", [3, 3], &options).unwrap();
    let supercell = integrals.supercell.clone().unwrap();
    let bands = mean_field_bands(&integrals, &reference, &supercell.kpoints()).unwrap();
    let np = bands.n_primitive;
    assert_eq!(bands.spins, 1);
    let mut unfolded = bands.eigenvalues.clone();
    unfolded.sort_by(f64::total_cmp);
    let mut direct = reference.energies[0].clone();
    direct.sort_by(f64::total_cmp);
    assert_eq!(unfolded.len(), direct.len());
    for (a, b) in unfolded.iter().zip(&direct) {
        // Measured: 3e-9 Ha on a 5.2 Ha virtual; the 2s functions make the overlap
        // ill-conditioned and S^{1/2}, S(k)^{-1/2} amplify its round-off.
        assert!((a - b).abs() < 1e-8, "unfolded {a} vs supercell {b}");
    }
    // Every band's Lowdin weights sum to one.
    for chunk in bands.weights.chunks(np) {
        assert!((chunk.iter().sum::<f64>() - 1.).abs() < 1e-10);
    }
}

#[test]
fn unfolding_a_nearest_neighbor_chain_gives_the_analytic_band_everywhere() {
    // A synthetic tight-binding chain of 8 cells, one orbital each: F_{R,R+-1} = t, S = 1.
    // Its hopping is shorter than half the supercell, so the interpolated band is exactly
    // eps(k) = e0 + 2 t cos(2 pi k) at every k, on and off the mesh.
    let primitive = Geometry::new(
        vec![1],
        vec![[0.; 3]],
        [[1.0, 0., 0.], [0., 10., 0.], [0., 0., 10.]],
        [true, false, false],
        LengthUnit::Bohr,
    )
    .unwrap();
    let n = 8;
    let (supercell, geometry) = Supercell::new(&primitive, [n, 1, 1]).unwrap();
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let basis =
        mandacaru_basis::Basis::build(&ctx, &geometry, crate::basis_specs::GTO_MINIMAL).unwrap();
    let cells = supercell.orbital_cells(&basis).unwrap();
    let centers: Vec<_> = basis.orbitals.iter().map(|o| o.center).collect();
    let (e0, t) = (-0.3, -0.1);
    let overlap = DMatrix::<f64>::identity(n, n);
    let fock = DMatrix::from_fn(n, n, |i, j| {
        let d = (i as i64 - j as i64).rem_euclid(n as i64);
        if d == 0 {
            e0
        } else if d == 1 || d == n as i64 - 1 {
            t
        } else {
            0.
        }
    });
    let k: Vec<[f64; 3]> = (0..17)
        .map(|i| [-0.5 + i as f64 / 16. + 0.013, 0., 0.])
        .collect();
    let bands = supercell
        .unfold(&cells, &centers, &overlap, &[fock], &k)
        .unwrap();
    for (point, value) in k.iter().zip(&bands.eigenvalues) {
        let exact = e0 + 2. * t * (2. * std::f64::consts::PI * point[0]).cos();
        assert!(
            (value - exact).abs() < 1e-13,
            "k = {}: {value} vs {exact}",
            point[0]
        );
    }
    // The Bloch operator of a single-orbital chain is the normalized plane wave.
    let orthonormal = DMatrix::<C64>::identity(n, n);
    let w = supercell
        .bloch_operators(&cells, &orthonormal, &[[0.25, 0., 0.]])
        .unwrap();
    let norm: f64 = w[0].iter().map(|v| v.norm_sqr()).sum();
    assert!((norm - 1.).abs() < 1e-14);
}

#[test]
fn a_metallic_chain_reaches_the_rhf_minimum_not_the_level_shifted_saddle() {
    // Four cells of the a = 2 A chain: the k = +-1/4 pair is degenerate at the Fermi level. A
    // level-shifted SCF can stop on a symmetric, non-aufbau stationary point and call it
    // converged; the minimum mixes the pair. The aufbau gate restarts from such a saddle with the
    // pair mixed, so the state is aufbau and no determinant rotated out of it lies lower.
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    // A cell with 10 A of vacuum transversely.
    let primitive = Geometry::new(
        vec![1],
        vec![[0.; 3]],
        [[2.0, 0., 0.], [0., 10., 0.], [0., 0., 10.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let integrals = supercell(&ctx, &primitive, [4, 1, 1], 0.35);
    let reference = integrals
        .mean_field("rhf", [2, 2], &ScfOptions::default())
        .unwrap();
    assert!(reference.converged);
    let levels = &reference.energies[0];
    assert!(levels[1] < levels[2], "not aufbau: {levels:?}");
    // The closed-shell energy of the determinant with the occupied orbitals `occupied` (columns
    // in the molecular-orbital basis of the model).
    let model = reference.model(&integrals).unwrap();
    let m = model.m;
    assert_eq!(m, 4);
    let energy = |occupied: [[f64; 4]; 2]| {
        let d = |p: usize, q: usize| occupied.iter().map(|c| c[p] * c[q]).sum::<f64>();
        let mut e = 0.;
        for p in 0..m {
            for q in 0..m {
                e += 2. * model.one.as_slice()[p * m + q].re * d(q, p);
                for r in 0..m {
                    for s in 0..m {
                        e += model.two.get(p, q, r, s).re
                            * (2. * d(r, p) * d(s, q) - d(s, p) * d(r, q));
                    }
                }
            }
        }
        e
    };
    let ground = [[1., 0., 0., 0.], [0., 1., 0., 0.]];
    let e0 = energy(ground);
    assert!(
        (e0 - reference.electronic_energy).abs() < 1e-8,
        "{e0} against {}",
        reference.electronic_energy
    );
    for angle in [-1.2f64, -0.5, -0.1, 0.1, 0.5, 1.2] {
        for (i, a) in [(0, 2), (0, 3), (1, 2), (1, 3)] {
            let mut rotated = ground;
            rotated[i][i] = angle.cos();
            rotated[i][a] = angle.sin();
            let e = energy(rotated);
            assert!(e > e0 - 1e-10, "{i} -> {a} by {angle}: {e} below {e0}");
        }
    }
}

/// RHF energy per cell (Hartree) of the H2 chain (a = 3 A, d = 0.74 A, 8 A vacuum, 2 cells) with
/// every atom shifted by `shift` Angstrom along the chain.
fn h2_chain_energy(ctx: &Context, h: f64, shift: f64) -> f64 {
    let primitive = Geometry::new(
        vec![1, 1],
        vec![[shift, 0., 0.], [0.74 + shift, 0., 0.]],
        [[3.0, 0., 0.], [0., 8., 0.], [0., 0., 8.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let integrals = supercell(ctx, &primitive, [2, 1, 1], h);
    let options = ScfOptions {
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let rhf = integrals.mean_field("rhf", [2, 2], &options).unwrap();
    (rhf.electronic_energy + integrals.nuclear) / 2.
}

#[test]
fn the_energy_does_not_depend_on_where_the_crystal_sits_on_the_grid() {
    // Band-limited orbitals and a G-space ion potential: a rigid translation by a fraction of a
    // grid step changes only phases. Before (point-sampled cusp, softened -Z/r), the same chain
    // moved by 6 meV per cell at 0.001 A and by up to 0.65 eV at 0.1 A (grid_spacing 0.2).
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for h in [0.25, 0.15] {
        let reference = h2_chain_energy(&ctx, h, 0.);
        for fraction in [0.001 / h, 0.25, 0.5, 0.731] {
            let moved = h2_chain_energy(&ctx, h, fraction * h);
            assert!(
                (moved - reference).abs() < 1e-9,
                "h = {h}, shift {:.4} A: {:e} Ha",
                fraction * h,
                moved - reference
            );
        }
    }
}

#[test]
fn the_energy_converges_monotonically_with_the_grid() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let energies: Vec<f64> = [0.3, 0.25, 0.2, 0.15]
        .iter()
        .map(|&h| h2_chain_energy(&ctx, h, 0.))
        .collect();
    for pair in energies.windows(2) {
        assert!(pair[1] < pair[0], "not monotone: {energies:?}");
    }
    // Successive differences shrink as the band limit grows.
    let steps: Vec<f64> = energies.windows(2).map(|p| p[0] - p[1]).collect();
    assert!(steps[2] < steps[0], "not converging: {energies:?}");
}

#[test]
fn a_band_limited_orbital_peaks_at_its_center() {
    // The Fourier synthesis puts each orbital where its atom is (a sign error would mirror it).
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let primitive = Geometry::new(
        vec![1],
        vec![[1.2, 2.0, 2.5]],
        [[4.0, 0., 0.], [0., 5., 0.], [0., 0., 6.]],
        [true, true, true],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let integrals = supercell(&ctx, &primitive, [1, 1, 1], 0.2);
    let g = integrals.grid.index.points();
    let mut row = vec![0.; g];
    integrals.samples.widen_range(0, &mut row).unwrap();
    let peak = (0..g).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
    let point = integrals.grid.point(peak);
    let center = integrals.basis.orbitals[0].center;
    let distance = (0..3)
        .map(|j| (point[j] - center[j]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(distance < 0.2 / BOHR, "peak {point:?} vs center {center:?}");
}

/// The orbital stack and the one-body matrices of a float32 supercell are the float64 ones to
/// float32 accuracy.
#[test]
fn the_float32_supercell_stack_follows_the_float64_stack() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let primitive = chain(2.0);
    let spacing = 0.35 / BOHR;
    let basis = crate::basis_specs::GTO_MINIMAL;
    let wide =
        MolecularIntegrals::supercell(&ctx, &primitive, [2, 1, 1], basis, spacing, None).unwrap();
    // The float32 supercell is formed in float32 (a `MolecularIntegrals<f32>`).
    let narrow =
        MolecularIntegrals::<f32>::supercell_in(&ctx, &primitive, [2, 1, 1], basis, spacing, None)
            .unwrap();
    assert_eq!(narrow.precision(), Precision::Float32);
    let widen = |m: &mandacaru_math::Buffer<f32>| -> Vec<f64> {
        m.as_slice().iter().map(|&v| f64::from(v)).collect()
    };
    // Measured: orbital rows 18 float32 epsilons of the peak, the overlap matrix 53 (the one-body
    // matrices 8 to 26); the gate is 256 epsilons, the float32 gate of this type.
    let gate = 256. * f64::from(f32::EPSILON);
    let g = wide.grid.index.points();
    for orbital in 0..wide.basis.orbitals.len() {
        let (mut a, mut b) = (vec![0.; g], vec![0.; g]);
        wide.samples.widen_range(orbital, &mut a).unwrap();
        narrow.samples.widen_range(orbital, &mut b).unwrap();
        let peak = a.iter().fold(0_f64, |m, v| m.max(v.abs()));
        let gap = a
            .iter()
            .zip(&b)
            .fold(0_f64, |m, (x, y)| m.max((x - y).abs()));
        println!("orbital {orbital}: peak {peak:.4e} gap {gap:.3e}");
        assert!(
            gap < gate * peak,
            "orbital {orbital}: gap {gap:e} of {peak:e}"
        );
    }
    // The one-body matrices of the float32 supercell are contracted from its image-summed rows
    // (re-evaluating the isolated orbitals would give another Hamiltonian).
    for (name, a, b) in [
        ("overlap", &wide.overlap, widen(&narrow.overlap)),
        ("kinetic", &wide.kinetic, widen(&narrow.kinetic)),
        ("potential", &wide.potential, widen(&narrow.potential)),
        ("one", &wide.one, widen(&narrow.one)),
    ] {
        let peak = a.as_slice().iter().fold(0_f64, |m, v| m.max(v.abs()));
        let gap = a
            .as_slice()
            .iter()
            .zip(&b)
            .fold(0_f64, |m, (x, y)| m.max((x - y).abs()));
        println!("{name}: peak {peak:.4e} gap {gap:.3e}");
        assert!(gap < gate * peak, "{name}: gap {gap:e} of {peak:e}");
    }
    assert!((wide.nuclear - f64::from(narrow.nuclear)).abs() < 1e-7 * wide.nuclear.abs());
    // A float32 supercell is continued at a geometry in float32 too (the same geometry gives the
    // same matrices).
    let again = narrow.at_geometry(narrow.geometry.clone()).unwrap();
    assert_eq!(again.precision(), Precision::Float32);
    assert_eq!(again.one.as_slice(), narrow.one.as_slice());
}

/// `a + c / L + b / L^3` by least squares on `(L, y)` rows: `(a, c, b)`.
fn inverse_power_fit(rows: &[(f64, f64)]) -> (f64, f64, f64) {
    let design = DMatrix::from_fn(rows.len(), 3, |i, j| rows[i].0.powi(-[0, 1, 3][j]));
    let values = nalgebra::DVector::from_iterator(rows.len(), rows.iter().map(|r| r.1));
    let normal = design.transpose() * &design;
    let x = normal.lu().solve(&(design.transpose() * values)).unwrap();
    (x[0], x[1], x[2])
}

/// A measurement: the box scatter of the all-electron supercell's one-body integrals. H2 in
/// cubic boxes of side `n x grid_spacing` (`n` from 24 to 60 step 4, at 0.3 and 0.2 A, one offset):
/// the 1s kinetic and overlap diagonals, which an isolated molecule's box leaves constant once the
/// tails fit, against their mean over the boxes of 12 A and more, and the RHF HOMO's residual from
/// `a + c / L + b / L^3`. Alongside, the lattice sum the band limit performs on a model (a Slater
/// 1s, `zeta = 1.2`, on the same boxes): `sum_G |phi(G)|^2 w(G)^2 / Omega` and its kinetic
/// counterpart with the sharp cutoff `w = 1` below `k_c` (`molecular::periodic::sample_images`)
/// and with cosine-squared tapers from `0.9`, `0.8`, `0.7` and `0.5 k_c`, each against its own limit (the
/// radial integral). Measured: the kinetic diagonal
/// departs from its mean by 3.1e-4 Ha at 0.3 A and 8.2e-5 at 0.2 A; on the model the sharp edge
/// scatters the kinetic sum by 1.6e-3 and 4.3e-4, a taper from 0.9 k_c by 1.5e-4 and 1.7e-5 but
/// lowers the kinetic limit by 2.1e-2 and 9.0e-3 Ha (from 0.7 k_c: 6.9e-5, 4.4e-6; 7.5e-2,
/// 3.5e-2): the taper's bias exceeds the scatter it removes, so the basis keeps its sharp band
/// limit. Gates the measured floor of the kinetic
/// scatter (1e-3 and 2e-4 Ha).
#[test]
fn the_box_scatter_of_the_supercell_is_measured_against_its_band_limit() {
    let ctx = Context::new(Some(4), 1800 << 20).unwrap();
    let options = ScfOptions {
        tolerance: 1e-11,
        ..ScfOptions::default()
    };
    for spacing in [0.3, 0.2] {
        let (mut kinetic, mut overlap, mut levels) = (Vec::new(), Vec::new(), Vec::new());
        let nodes: Vec<usize> = if spacing > 0.25 {
            (24..=60).step_by(4).collect()
        } else {
            (36..=84).step_by(6).collect()
        };
        for &n in &nodes {
            let side = n as f64 * spacing;
            let cell = [[side, 0., 0.], [0., side, 0.], [0., 0., side]];
            let c = side / 2.;
            let geometry = Geometry::new(
                vec![1, 1],
                vec![[c - 0.37, c, c], [c + 0.37, c, c]],
                cell,
                [true; 3],
                LengthUnit::Angstrom,
            )
            .unwrap();
            let crystal = supercell(&ctx, &geometry, [1, 1, 1], spacing);
            let m = crystal.m();
            let rhf = crystal.mean_field("rhf", [1, 1], &options).unwrap();
            assert!(rhf.converged);
            let l = side / BOHR;
            let (t, s) = (crystal.kinetic.as_slice()[0], crystal.overlap.as_slice()[0]);
            println!("H2 {spacing} A n {n} (L {side:.1} A): <1s|T|1s> {t:.9} <1s|1s> {s:.9} HOMO {:.8} Ha ({m} orbitals)", rhf.energies[0][0]);
            kinetic.push((side, t));
            overlap.push((side, s));
            levels.push((l, rhf.energies[0][0]));
        }
        let spread = |rows: &[(f64, f64)]| {
            let tail: Vec<f64> = rows.iter().filter(|r| r.0 >= 12.).map(|r| r.1).collect();
            let mean = tail.iter().sum::<f64>() / tail.len() as f64;
            tail.iter().fold(0f64, |w, v| w.max((v - mean).abs()))
        };
        let (a, c, b) = inverse_power_fit(&levels);
        let residual = levels.iter().fold(0f64, |w, &(l, e)| {
            w.max((e - a - c / l - b / l.powi(3)).abs())
        });
        println!("H2 {spacing} A: boxes of 12 A and more, largest departure from the mean: kinetic {:.2e} Ha, overlap {:.2e}; HOMO residual of a + c/L + b/L^3 {residual:.2e} Ha", spread(&kinetic), spread(&overlap));
        assert!(
            spread(&kinetic) < if spacing > 0.25 { 1e-3 } else { 2e-4 },
            "{spacing}: {:e}",
            spread(&kinetic)
        );
        // The model lattice sum on the same boxes.
        let zeta: f64 = 1.2;
        let phi2 =
            |k: f64| 64. * std::f64::consts::PI * zeta.powi(5) / (zeta * zeta + k * k).powi(4);
        let grid_spacing = spacing / BOHR;
        let cutoff = std::f64::consts::PI / (2. * grid_spacing);
        for start in [1.0, 0.9, 0.8, 0.7, 0.5] {
            let w = |k: f64| {
                if k >= cutoff {
                    0.
                } else if k <= start * cutoff || start >= 1. {
                    1.
                } else {
                    (0.5 * std::f64::consts::PI * (k / cutoff - start) / (1. - start))
                        .cos()
                        .powi(2)
                }
            };
            // The limit: (1 / 2 pi^2) int k^2 |phi|^2 w^2 dk (norm) and with k^2 / 2 (kinetic).
            let steps = 200_000;
            let dk = cutoff / steps as f64;
            let (mut norm_limit, mut kinetic_limit) = (0., 0.);
            for i in 0..steps {
                let k = (i as f64 + 0.5) * dk;
                let f = k * k * phi2(k) * w(k).powi(2) * dk / (2. * std::f64::consts::PI.powi(2));
                norm_limit += f;
                kinetic_limit += 0.5 * k * k * f;
            }
            let (mut norms, mut kinetics) = (Vec::new(), Vec::new());
            for &n in &nodes {
                let l = n as f64 * grid_spacing;
                let g = 2. * std::f64::consts::PI / l;
                let reach = (cutoff / g).ceil() as i64;
                let (mut norm, mut kin) = (0., 0.);
                for x in -reach..=reach {
                    for y in -reach..=reach {
                        for z in -reach..=reach {
                            let k = g * ((x * x + y * y + z * z) as f64).sqrt();
                            let weight = w(k).powi(2) * phi2(k) / l.powi(3);
                            norm += weight;
                            kin += 0.5 * k * k * weight;
                        }
                    }
                }
                norms.push((n as f64 * spacing, norm - norm_limit));
                kinetics.push((n as f64 * spacing, kin - kinetic_limit));
            }
            let largest = |rows: &[(f64, f64)]| {
                rows.iter()
                    .filter(|r| r.0 >= 12.)
                    .fold(0f64, |w, r| w.max(r.1.abs()))
            };
            println!(
                "model 1s {spacing} A taper from {start} k_c: norm limit {norm_limit:.6} (sharp limit loses {:.2e}), kinetic limit {kinetic_limit:.6}; lattice sum minus limit on boxes of 12 A and more: norm {:.2e}, kinetic {:.2e} Ha",
                1. - norm_limit, largest(&norms), largest(&kinetics)
            );
        }
    }
}

#[test]
fn correlated_bands_match_spectral_on_mesh_and_interpolate_periodically() {
    use mandacaru_molecular::double_factorized::Representation;
    use mandacaru_molecular::periodic::{bloch_spectral, correlated_bands};
    use mandacaru_quantum::{model::ProblemOptions, ModelProblem, SolveOptions};

    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let primitive = Geometry::new(
        vec![1, 1],
        vec![[0., 0., 0.], [0.74, 0., 0.]],
        [[2.4, 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let integrals = MolecularIntegrals::supercell(
        &ctx,
        &primitive,
        [2, 1, 1],
        crate::basis_specs::GTO_MINIMAL,
        0.45 / BOHR,
        None,
    )
    .unwrap();
    let rhf = integrals
        .mean_field(
            "rhf",
            [2, 2],
            &ScfOptions {
                tolerance: 1e-12,
                ..Default::default()
            },
        )
        .unwrap();
    let (model, momentum) = rhf
        .bloch_model(&integrals, None, Representation::Dense)
        .unwrap();
    let problem = model
        .problem_with(
            &ctx,
            &ProblemOptions {
                bloch_momentum: Some(momentum),
                ..crate::point_group_support::adapt_options()
            },
        )
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                max_growth: 8,
                gradient_tolerance: Some(1e-6),
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let basis = problem.register("correlated bands").unwrap();
    let state_buf = solved.state.buffer();
    let occ_state: Vec<(u64, C64)> = basis
        .indices
        .as_slice()
        .iter()
        .zip(state_buf.as_slice().iter())
        .filter(|(_, c)| c.norm_sqr() > 0.)
        .map(|(&ket, &c)| (problem.encoding.decode(ket), c))
        .collect();
    let supercell = integrals.supercell.as_ref().unwrap();
    let mesh_k = supercell.kpoints();
    let spec = bloch_spectral(&ctx, &integrals, &rhf, &model, &occ_state, &mesh_k, 64).unwrap();
    let (qp_energy, _, _) = spec.summary();
    let on_mesh =
        correlated_bands(&ctx, &integrals, &rhf, &model, &occ_state, &mesh_k, 64).unwrap();
    let n = spec.n_primitive;
    for k_idx in 0..mesh_k.len() {
        let mut expected: Vec<f64> = (0..n).map(|nu| qp_energy[(k_idx * n + nu) * 2]).collect();
        expected.sort_by(f64::total_cmp);
        for b in 0..n {
            let got = on_mesh.eigenvalues[k_idx * n + b];
            assert!(
                (got - expected[b]).abs() < 1e-10,
                "mesh k={k_idx} band={b}: {got} vs {}",
                expected[b]
            );
        }
    }
    let path_k = [
        [0.0, 0.0, 0.0],
        [0.125, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [0.375, 0.0, 0.0],
        [0.5, 0.0, 0.0],
    ];
    let shifted_k: Vec<[f64; 3]> = path_k.iter().map(|k| [k[0] + 1.0, k[1], k[2]]).collect();
    let bands_path =
        correlated_bands(&ctx, &integrals, &rhf, &model, &occ_state, &path_k, 64).unwrap();
    let bands_shifted =
        correlated_bands(&ctx, &integrals, &rhf, &model, &occ_state, &shifted_k, 64).unwrap();
    for (a, b) in bands_path
        .eigenvalues
        .iter()
        .zip(&bands_shifted.eigenvalues)
    {
        assert!((a - b).abs() < 1e-12, "periodicity miss: {a} vs {b}");
    }
    let mf_path = mean_field_bands(&integrals, &rhf, &path_k).unwrap();
    let max_shift = bands_path
        .eigenvalues
        .iter()
        .zip(&mf_path.eigenvalues)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_shift > 1e-4,
        "expected non-zero correlation shift, got {max_shift}"
    );
    // The same state (each amplitude rounded once) through the float32 Lehmann sum and the float32
    // interpolation: the bands are float32 numbers and differ from the float64 ones by the
    // rounding of the float32 sums, far below the correlation shift they interpolate.
    let narrow_state: Vec<(u64, nalgebra::Complex<f32>)> = occ_state
        .iter()
        .map(|&(ket, c)| (ket, nalgebra::Complex::new(c.re as f32, c.im as f32)))
        .collect();
    // The reference, the integrals and the model of the float32 run are float32 ones (every
    // number rounded once from the float64 ones), the supercell is shared.
    let narrow_integrals = integrals.converted::<f32>().unwrap();
    let narrow_rhf = rhf.converted::<f32>(&ctx).unwrap();
    let narrow_model = model.converted::<f32>(&ctx).unwrap();
    let narrow = correlated_bands(
        &ctx,
        &narrow_integrals,
        &narrow_rhf,
        &narrow_model,
        &narrow_state,
        &path_k,
        64,
    )
    .unwrap();
    let difference = narrow
        .eigenvalues
        .iter()
        .zip(&bands_path.eigenvalues)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0.0_f64, f64::max);
    let bound = 64. * f64::from(f32::EPSILON) * max_shift.max(1.);
    println!("float32 correlated bands differ from float64 by {difference:.3e} Ha (bound {bound:.3e}; shift {max_shift:.3e})");
    assert!(difference < bound);
    let gap = (narrow.chemical_potential as f64 - bands_path.chemical_potential).abs();
    println!("float32 chemical potential differs from float64 by {gap:.3e} Ha");
    assert!(gap < bound);
}

#[test]
fn charged_bvk_supercell_uses_neutralizing_background_and_converges_with_cell_size() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut energies = Vec::new();
    for length in [3.5, 5.0] {
        let primitive = Geometry::new(
            vec![2],
            vec![[0.; 3]],
            [[length, 0., 0.], [0., length, 0.], [0., 0., length]],
            [true, true, true],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let integrals = supercell(&ctx, &primitive, [1, 1, 1], 0.35);
        let particles = integrals.particles(1, 1.0, None).unwrap();
        assert_eq!(particles, [1, 0]);
        let uhf = integrals
            .mean_field("uhf", particles, &ScfOptions::default())
            .unwrap();
        assert!(
            uhf.converged,
            "charged BvK supercell L={length} did not converge"
        );
        let e = uhf.total_free_energy(&integrals);
        assert!(e.is_finite());
        energies.push((length, e));
    }
    assert!(
        (energies[1].1 - energies[0].1).abs() < 0.2,
        "charged supercell energies diverged: {energies:?}"
    );
}
