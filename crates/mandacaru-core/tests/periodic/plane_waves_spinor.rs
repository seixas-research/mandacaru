//! The two-component plane-wave ground state (`mandacaru_periodic::plane_waves`) of a crystal with a
//! spin-orbit dataset: Kramers pairs of a nonmagnetic crystal, the splitting of the valence band
//! top at Gamma, the four Pauli channels of a magnetic crystal that carries no moment, the
//! Hermitian operator and float32. Its forces and stress are in `plane_waves_spinor_gradients`.

use crate::plane_waves_forces::{grid, options, EV};
use crate::setup_support::{self, Spec};
use mandacaru_math::{fft::Fft3, Context, Real};
use mandacaru_periodic::{
    plane_waves::{self, Basis, PlaneWaveResult, Projections, Request, SpinOrbit, SpinorOperator},
    real::PeriodicReal,
    setup::parse::create_medium_setup_directed,
};
use nalgebra::{DMatrix, Matrix3};
use num_complex::Complex;

/// Two atoms of `symbol` in the diamond cell of cubic edge `edge` (Bohr) on the mesh `mesh`.
fn diamond(symbol: &'static str, edge: f64, cutoff: f64, mesh: [usize; 3]) -> Spec {
    let mut spec = setup_support::fixture_spec("si_so");
    spec.symbols = vec![symbol; 2];
    let a = edge / 2.;
    spec.lattice = Matrix3::from_columns(&[
        nalgebra::Vector3::new(0., a, a),
        nalgebra::Vector3::new(a, 0., a),
        nalgebra::Vector3::new(a, a, 0.),
    ]);
    spec.mesh = mesh;
    spec.grid = [grid(cutoff, edge / 2f64.sqrt()); 3];
    spec
}

fn solve<R: PeriodicReal>(
    spec: &Spec,
    cutoff: f64,
    forces: bool,
) -> mandacaru_math::Result<PlaneWaveResult<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let directions = vec![[0., 0., 1.]; input.atoms.len()];
    let setup = create_medium_setup_directed(&ctx, input, directions, datasets)?;
    let medium = setup.medium_in::<R>(&ctx)?;
    let request = Request {
        cutoff,
        bands: None,
        forces,
        stress: false,
    };
    let (energy, density) = if std::mem::size_of::<R>() == 4 {
        (1e-5, 5e-4)
    } else {
        (1e-9, 1e-7)
    };
    plane_waves::solve(&setup, &medium, &request, &options(energy, density))
}

#[test]
fn a_nonmagnetic_spin_orbit_crystal_has_kramers_pairs_at_every_k() {
    let cutoff = 5.;
    let spec = diamond("Si", 10.26, cutoff, [2, 1, 1]);
    let result = solve::<f64>(&spec, cutoff, false).unwrap();
    assert!(result.converged);
    let mut worst: f64 = 0.;
    for levels in &result.eigenvalues {
        for pair in levels.chunks_exact(2) {
            worst = worst.max((pair[0] - pair[1]).abs());
        }
    }
    println!(
        "Si spinor: E = {:.8} Ha, {} iterations, worst Kramers gap {worst:.2e} Ha, levels {:?}",
        result.energy,
        result.iterations,
        &result.eigenvalues[0][..8]
    );
    assert!(worst < 1e-6);
    assert_eq!(result.spins, 1);
}

/// The levels of a Gamma-only crystal grouped by degeneracy within `tolerance`: `(level, size)`.
fn multiplets(levels: &[f64], tolerance: f64) -> Vec<(f64, usize)> {
    let mut groups: Vec<(f64, usize)> = Vec::new();
    for &e in levels {
        match groups.last_mut() {
            Some((value, size)) if (e - *value).abs() < tolerance => *size += 1,
            _ => groups.push((e, 1)),
        }
    }
    groups
}

#[test]
fn the_valence_band_top_of_silicon_splits_four_and_two_at_gamma() {
    let cutoff = 6.;
    let spec = diamond("Si", 10.26, cutoff, [1, 1, 1]);
    let result = solve::<f64>(&spec, cutoff, false).unwrap();
    let levels: Vec<f64> = result.eigenvalues[0].iter().map(|e| e.report()).collect();
    let groups = multiplets(&levels, 1e-5);
    let mut scalar = spec.clone();
    scalar.spinor = false;
    let plain = solve::<f64>(&scalar, cutoff, false).unwrap();
    let triplet = plain.eigenvalues[0][1].report();
    let (lower, upper) = (groups[1], groups[2]);
    let split = (upper.0 - lower.0) * EV * 1e3;
    println!(
        "Si Gamma: multiplets (meV above the scalar triplet, size) {:?}; splitting {split:.1} meV \
         (experiment 44), spinor E {:.8}, scalar E {:.8} Ha",
        groups
            .iter()
            .map(|(e, n)| (((e - triplet) * EV * 1e3).round(), *n))
            .collect::<Vec<_>>(),
        result.energy,
        plain.energy
    );
    assert_eq!((lower.1, upper.1), (2, 4), "{groups:?}");
    assert!(split > 20. && split < 80., "{split}");
    // The spin-orbit term has no trace: the centre of gravity of the six levels is the scalar level.
    let centre = (2. * lower.0 + 4. * upper.0) / 6.;
    assert!(
        (centre - triplet).abs() * EV * 1e3 < 2.,
        "{centre} {triplet}"
    );
}

/// One atom of `symbol` alone in a cubic box of `side` Bohr, at Gamma.
fn atom(symbol: &'static str, side: f64, cutoff: f64) -> Spec {
    let mut spec = setup_support::fixture_spec("si_so");
    spec.symbols = vec![symbol];
    spec.fractional = vec![[0.; 3]];
    spec.moments = vec![0.];
    spec.lattice = Matrix3::from_diagonal_element(side);
    spec.mesh = [1, 1, 1];
    spec.grid = [grid(cutoff, side); 3];
    spec
}

/// The splitting (eV) of the outer `p` shell of an atom in a box: the first quadruplet that is not
/// full (`j = 3/2`) minus the doublet below it (`j = 1/2`), the `d` and `s` shells being full.
fn p_splitting(symbol: &'static str, side: f64, cutoff: f64) -> f64 {
    let spec = atom(symbol, side, cutoff);
    let result = solve::<f64>(&spec, cutoff, false).unwrap();
    assert!(result.converged, "{symbol}");
    let levels: Vec<f64> = result.eigenvalues[0].iter().map(|e| e.report()).collect();
    let groups = multiplets(&levels, 1e-5);
    let occupation = |start: usize, size: usize| {
        result.occupations[0][start..start + size]
            .iter()
            .map(|f| f.report())
            .sum::<f64>()
            / size as f64
    };
    let mut start = 0;
    let mut starts = Vec::new();
    for &(_, size) in &groups {
        starts.push(start);
        start += size;
    }
    let at = (1..groups.len())
        .find(|&i| groups[i].1 == 4 && groups[i - 1].1 == 2 && occupation(starts[i], 4) < 0.9)
        .unwrap_or_else(|| panic!("{symbol}: no p doublet and quadruplet in {groups:?}"));
    assert!(
        groups[at].0 > groups[at - 1].0,
        "j = 1/2 lies below j = 3/2"
    );
    (groups[at].0 - groups[at - 1].0) * EV
}

#[test]
fn the_p_shell_of_a_heavier_atom_splits_more_than_that_of_silicon() {
    let (side, cutoff) = (9., 8.);
    let silicon = p_splitting("Si", side, cutoff);
    let germanium = p_splitting("Ge", side, cutoff);
    println!(
        "p shell, j = 3/2 above j = 1/2: Si {:.1} meV, Ge {:.1} meV",
        silicon * 1e3,
        germanium * 1e3
    );
    // The atomic 4p splitting of germanium is about 0.2 eV (the squeezed box makes it larger);
    // the 3p splitting of silicon is a few tens of meV.
    assert!(silicon > 0.005 && silicon < 0.08, "{silicon}");
    assert!(germanium > 0.1 && germanium < 0.8, "{germanium}");
    assert!(germanium > 3. * silicon, "{germanium} {silicon}");
}

#[test]
fn the_four_pauli_channels_of_a_crystal_without_moments_give_its_two_channel_energy() {
    let cutoff = 5.;
    let plain = diamond("Si", 10.26, cutoff, [2, 1, 1]);
    let mut spin = plain.clone();
    spin.spin = true;
    let (a, b) = (
        solve::<f64>(&plain, cutoff, false).unwrap(),
        solve::<f64>(&spin, cutoff, false).unwrap(),
    );
    println!(
        "Si spinor: charge channel {:.9} Ha, four channels {:.9} Ha, moment {:.2e}",
        a.energy, b.energy, b.magnetization
    );
    assert_eq!(b.density.len(), 4 * a.density.len());
    assert!((a.energy - b.energy).abs() < 1e-7);
    assert!(b.magnetization < 1e-6);
}

#[test]
fn the_energy_of_a_magnetic_atom_does_not_depend_on_the_direction_of_its_moment() {
    let cutoff = 300. / EV;
    let energy = |direction: [f64; 3]| {
        let mut spec = crate::plane_waves_forces::hydrogen(cutoff, 7., &[[0.; 3]]);
        spec.symbols = vec!["Li"];
        spec.library = "lda-fr";
        spec.spinor = true;
        spec.spin = true;
        spec.moments = vec![1.];
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let (input, datasets) = spec.input(&ctx);
        let setup = create_medium_setup_directed(&ctx, input, vec![direction], datasets).unwrap();
        let medium = setup.medium_in::<f64>(&ctx).unwrap();
        let request = Request {
            cutoff,
            bands: None,
            forces: false,
            stress: false,
        };
        let result = plane_waves::solve(&setup, &medium, &request, &options(1e-9, 1e-7)).unwrap();
        assert!(result.converged);
        (result.energy.report(), result.magnetization.report())
    };
    let (ez, mz) = energy([0., 0., 1.]);
    let (ex, mx) = energy([1., 0., 0.]);
    println!("Li atom: E(z) {ez:.9} (moment {mz:.5}), E(x) {ex:.9} (moment {mx:.5})");
    assert!(mz > 0.9 && mx > 0.9);
    assert!((ez - ex).abs() < 1e-5, "{ez} {ex}");
}

#[test]
fn the_spinor_hamiltonian_is_hermitian_and_the_overlap_positive() {
    let cutoff = 4.;
    let spec = diamond("Si", 10.26, cutoff, [1, 1, 1]);
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup_directed(&ctx, input, vec![[0., 0., 1.]; 2], datasets).unwrap();
    let medium = setup.medium_in::<f64>(&ctx).unwrap();
    let basis = Basis::<f64>::new(&ctx, &setup, cutoff).unwrap();
    let tables = plane_waves::species_tables(&ctx, &setup, &basis).unwrap();
    let projections = Projections::new(&ctx, &setup, &basis, &tables).unwrap();
    let spin_orbit = SpinOrbit::new(&ctx, &setup, &basis, &tables)
        .unwrap()
        .expect("a spin-orbit term");
    let operators = setup.operators().unwrap();
    let n = basis.sphere(0).len();
    let points = medium.grid.index.points();
    let mut rng = mandacaru_math::random::Rng(11);
    let potential: Vec<f64> = (0..4 * points).map(|_| 0.1 * rng.normal()).collect();
    let noise = DMatrix::from_fn(medium.p, medium.p, |_, _| {
        Complex::new(rng.normal(), rng.normal())
    });
    let coupling = &operators.ion_operator + (&noise + noise.adjoint()) * Complex::new(0.05, 0.);
    let mut fft = Fft3::<f64>::new(&ctx, medium.grid.index.shape()).unwrap();
    let mut operator = SpinorOperator::new(
        &ctx,
        basis.sphere(0),
        basis.kinetic(0),
        projections.matrix(0),
        &coupling,
        &operators.augmentation,
        Some((&spin_orbit, 0)),
        None,
        &potential,
        4,
        &mut fft,
    )
    .unwrap();
    use mandacaru_math::block_eigen::HermitianPair;
    assert_eq!(operator.dimension(), 2 * n);
    let x = DMatrix::from_fn(2 * n, 3, |_, _| Complex::new(rng.normal(), rng.normal()));
    let y = DMatrix::from_fn(2 * n, 3, |_, _| Complex::new(rng.normal(), rng.normal()));
    let (mut hx, mut hy) = (x.clone(), y.clone());
    operator.apply_h(&x, &mut hx).unwrap();
    operator.apply_h(&y, &mut hy).unwrap();
    let left = y.adjoint() * &hx;
    let right = (x.adjoint() * &hy).adjoint();
    let scale = left.iter().map(|z| z.norm()).fold(0., f64::max);
    let defect = (&left - &right).iter().map(|z| z.norm()).fold(0., f64::max) / scale;
    println!(
        "{} spinor components: H hermiticity defect {defect:.2e}",
        2 * n
    );
    assert!(defect < 1e-12, "{defect}");
    let (mut sx, mut sy) = (x.clone(), y.clone());
    operator.apply_s(&x, &mut sx).unwrap();
    operator.apply_s(&y, &mut sy).unwrap();
    let left = y.adjoint() * &sx;
    let right = (x.adjoint() * &sy).adjoint();
    let scale = left.iter().map(|z| z.norm()).fold(0., f64::max);
    assert!((&left - &right).iter().map(|z| z.norm()).fold(0., f64::max) / scale < 1e-12);
    let gram = x.adjoint() * &sx;
    let overlap = mandacaru_math::linalg::eigen((&gram + gram.adjoint()) * Complex::new(0.5, 0.))
        .unwrap()
        .0;
    assert!(overlap.iter().all(|&e| e > 0.), "{overlap:?}");
}

#[test]
fn a_float32_spin_orbit_crystal_agrees_with_float64() {
    let cutoff = 5.;
    let spec = diamond("Si", 10.26, cutoff, [1, 1, 1]);
    let wide = solve::<f64>(&spec, cutoff, false).unwrap();
    let narrow = solve::<f32>(&spec, cutoff, false).unwrap();
    println!(
        "float64 {:.7} Ha, float32 {:.7} Ha, top level {:.5} / {:.5}",
        wide.energy, narrow.energy, wide.eigenvalues[0][7], narrow.eigenvalues[0][7]
    );
    assert!((wide.energy - narrow.energy.report()).abs() < 1e-3);
    assert!((wide.eigenvalues[0][7] - narrow.eigenvalues[0][7].report()).abs() < 1e-3);
}
