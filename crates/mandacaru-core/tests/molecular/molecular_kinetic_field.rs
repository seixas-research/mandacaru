//! The kinetic energy density and the electron localization function of a molecular
//! Kohn-Sham state (`molecular::observables::kinetic`): the density is positive and bounded below
//! by von Weizsaecker's, integrates to the kinetic energy of the matrix the Hamiltonian was built
//! with (up to that grid's quadrature error), and one orbital gives an ELF of exactly one; the ELF
//! is the same for the restricted and the unrestricted form of a closed shell, for a rotated
//! molecule, and at any thread count. The exact gate is `bound_and_form`: tau against the
//! density-matrix form at 1e-10.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{
    observables::kinetic::{self, DENSITY_CUTOFF},
    observables::Field,
    MeanField, MolecularIntegrals,
};
use nalgebra::DMatrix;

const ANGSTROM: f64 = 1. / 0.529177210903;
const POINTS: usize = 22;
const STEP: f64 = 0.35;

/// A cubic grid at the origin over the box of `POINTS^3` points of step `STEP`, refined `r`
/// times: a permutation of the axes maps it onto itself.
fn cube(r: usize) -> SpatialGrid {
    let h = STEP * ANGSTROM / r as f64;
    SpatialGrid::new(
        [(POINTS - 1) * r + 1; 3],
        [0.; 3],
        [h, 0., 0., 0., h, 0., 0., 0., h],
        false,
    )
    .unwrap()
}

/// The molecule on the box.
fn integrals(ctx: &Context, numbers: &[u8], positions: &[[f64; 3]]) -> MolecularIntegrals {
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions.to_vec(),
        [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = cube(1);
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        r#"{"name":"HAO"}"#,
        "spectral",
        None,
        Default::default(),
    )
    .unwrap()
}

/// The middle of the box, in Angstrom.
const MID: f64 = 0.5 * (POINTS - 1) as f64 * STEP;

fn hydrogen(ctx: &Context) -> MolecularIntegrals {
    integrals(
        ctx,
        &[1, 1],
        &[[MID, MID, MID - 0.37], [MID, MID, MID + 0.37]],
    )
}

fn water_positions() -> [[f64; 3]; 3] {
    [
        [MID, MID, MID + 0.1173],
        [MID, MID + 0.7572, MID - 0.4692],
        [MID, MID - 0.7572, MID - 0.4692],
    ]
}

fn water(ctx: &Context, positions: &[[f64; 3]; 3]) -> MolecularIntegrals {
    integrals(ctx, &[8, 1, 1], positions)
}

/// A field on the integration grid with the matrix kinetic energy of its state.
struct Sampled {
    field: Field,
    kinetic_energy: f64,
}

fn sample(integrals: &MolecularIntegrals, state: &MeanField, quantity: &str) -> Sampled {
    Sampled {
        field: kinetic::sample(integrals, state, &integrals.grid, quantity).unwrap(),
        kinetic_energy: kinetic::kinetic_energy(integrals, state).unwrap(),
    }
}

/// `n`, `grad n` and `tau` at a grid point from the density matrix in the raw basis (no
/// diagonalization): the independent form the sampler is checked against.
struct Reference {
    raw: Vec<DMatrix<f64>>,
    multiplicity: f64,
}

impl Reference {
    fn new(integrals: &MolecularIntegrals, state: &MeanField) -> Self {
        let raw = state
            .densities
            .iter()
            .map(|d| &integrals.lowdin * d.map(|z| z.re) * integrals.lowdin.transpose())
            .collect();
        Self {
            raw,
            multiplicity: if state.densities.len() == 1 { 2. } else { 1. },
        }
    }
    fn at(&self, integrals: &MolecularIntegrals, point: [f64; 3]) -> (f64, [f64; 3], f64) {
        let m = integrals.m();
        let mut chi = vec![0.; m];
        integrals.basis.evaluate_at(0, point, &mut chi);
        let d: Vec<[f64; 3]> = integrals
            .basis
            .orbitals
            .iter()
            .map(|o| o.gradient(point))
            .collect();
        let (mut n, mut grad, mut tau) = (0., [0.; 3], 0.);
        for raw in &self.raw {
            for a in 0..m {
                for b in 0..m {
                    let w = self.multiplicity * raw[(a, b)];
                    n += w * chi[a] * chi[b];
                    for k in 0..3 {
                        grad[k] += 2. * w * chi[a] * d[b][k];
                        tau += 0.5 * w * d[a][k] * d[b][k];
                    }
                }
            }
        }
        (n, grad, tau)
    }
}

fn bound_and_form(integrals: &MolecularIntegrals, state: &MeanField, stride: usize) -> usize {
    let tau = sample(integrals, state, "kinetic_energy_density");
    let elf = sample(integrals, state, "elf");
    let reference = Reference::new(integrals, state);
    let grid = &integrals.grid;
    let mut checked = 0;
    for k in (0..grid.index.points()).step_by(stride) {
        let (n, grad, tau_ref) = reference.at(integrals, grid.point(k));
        let t = tau.field.values.as_slice()[k];
        assert!(t >= 0., "tau is negative at point {k}: {t:e}");
        assert!(
            (t - tau_ref).abs() <= 1e-10 * (1. + tau_ref),
            "point {k}: the orbital sum gives {t:e}, the density matrix {tau_ref:e}"
        );
        let e = elf.field.values.as_slice()[k];
        assert!((0. ..=1.).contains(&e), "ELF is {e} at point {k}");
        if n > 1e-10 {
            let weizsaecker = grad.iter().map(|g| g * g).sum::<f64>() / (8. * n);
            assert!(
                t - weizsaecker >= -1e-12 * (1. + t),
                "point {k}: tau {t:e} is below the von Weizsaecker bound {weizsaecker:e}"
            );
            checked += 1;
        }
        if n < DENSITY_CUTOFF * 0.99 {
            assert_eq!(
                e, 0.,
                "ELF is not zero below the density cutoff at point {k}"
            );
        }
    }
    checked
}

#[test]
fn one_orbital_gives_an_elf_of_one_and_a_density_on_the_weizsaecker_bound() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = hydrogen(&ctx);
    let state = integrals
        .kohn_sham("lda", [1, 1], false, &Default::default())
        .unwrap();
    let checked = bound_and_form(&integrals, &state, 5);
    assert!(checked > 100, "only {checked} points held density");
    let elf = sample(&integrals, &state, "elf");
    let reference = Reference::new(&integrals, &state);
    let mut worst = 0f64;
    for k in 0..integrals.grid.index.points() {
        let (n, _, _) = reference.at(&integrals, integrals.grid.point(k));
        if n >= DENSITY_CUTOFF {
            worst = worst.max((1. - elf.field.values.as_slice()[k]).abs());
        }
    }
    println!("H2: largest |1 - ELF| above the cutoff {worst:e}");
    assert!(worst < 1e-8, "ELF of one orbital misses 1 by {worst:e}");
}

/// The integral of the field against `Tr D T` of the Hamiltonian's kinetic matrix. This is a
/// size gate with a tolerance, not the exact one: the exact gate is `bound_and_form`, tau against
/// the density-matrix form at 1e-10, run by the two tests that call it. The field is quadrature of
/// analytic gradients: sampled six times finer it moves by 2e-3 (the first check), so it is
/// converged on the SCF's own grid. The matrix is the spectral Laplacian of that coarse grid, and
/// the two differ by that grid's quadrature error in the matrix, not by a formula. The relative
/// gap `(Tr D T - integral) / integral` of an SCF reconverged on the refined grid (a diagnostic of
/// the log, not rerun in the suite) is -4.1e-2 on the SCF grid, +1.9e-2 refined once (h/2) and
/// 1.9e-3 refined twice (h/3): it changes sign and closes. The h/4 point did not run (it exceeded
/// the 256 MB test budget), so the series stops at three points. The bound below is this test's
/// own gap, 4.2e-2 measured against `Tr D T`, with a 40 % margin.
#[test]
fn the_integral_of_the_density_matches_the_kinetic_matrix_to_the_quadrature_of_its_grid() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = hydrogen(&ctx);
    let state = integrals
        .kohn_sham("lda", [1, 1], false, &Default::default())
        .unwrap();
    let on = |grid: &SpatialGrid| {
        kinetic::sample(&integrals, &state, grid, "kinetic_energy_density")
            .unwrap()
            .integral
    };
    let (coarse, fine) = (on(&cube(1)), on(&cube(6)));
    let quadrature = (coarse - fine).abs() / fine;
    println!("H2: integral of tau {coarse:.8} on the SCF grid, {fine:.8} at h/6: {quadrature:e}");
    assert!(quadrature < 5e-3, "the field moves by {quadrature:e}");
    let tau = sample(&integrals, &state, "kinetic_energy_density");
    assert!((tau.field.electrons - 2.).abs() < 1e-10);
    let gap = (tau.field.integral - tau.kinetic_energy).abs() / tau.kinetic_energy;
    println!(
        "H2: integral of tau {:.8}, Tr D T {:.8}, relative gap {gap:e}",
        tau.field.integral, tau.kinetic_energy
    );
    assert!(gap < 6e-2, "relative gap {gap:e}");
}

#[test]
fn the_elf_of_water_is_bounded_and_spin_blind_for_a_closed_shell() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let integrals = water(&ctx, &water_positions());
    let restricted = integrals
        .kohn_sham("lda", [4, 4], false, &Default::default())
        .unwrap();
    let checked = bound_and_form(&integrals, &restricted, 11);
    assert!(checked > 100);
    let tau = sample(&integrals, &restricted, "kinetic_energy_density");
    let miss = (tau.field.integral - tau.kinetic_energy).abs() / tau.kinetic_energy;
    println!(
        "water: integral of tau {:.8}, Tr D T {:.8}, relative gap {miss:e}",
        tau.field.integral, tau.kinetic_energy
    );
    // The spectral kinetic matrix of this 0.35 Angstrom grid against the analytic-gradient field:
    // measured 2.1e-2 (the grid's quadrature gap, as in the H2 test above).
    assert!(miss < 3e-2, "relative gap {miss:e}");
    let elf = sample(&integrals, &restricted, "elf");
    let values = elf.field.values.as_slice();
    let peak = values.iter().copied().fold(0., f64::max);
    println!("water: largest ELF {peak}");
    assert!(peak > 0.8, "no localized pair: largest ELF {peak}");
    assert!(
        values.iter().any(|&v| v > 0. && v < 0.5),
        "the ELF never leaves the localized values"
    );
    // The unrestricted form of the same closed shell sums two equal channels.
    let unrestricted = integrals
        .kohn_sham("lda", [4, 4], true, &Default::default())
        .unwrap();
    assert_eq!(unrestricted.densities.len(), 2);
    let other = sample(&integrals, &unrestricted, "elf");
    let worst = values
        .iter()
        .zip(other.field.values.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!("water: restricted against unrestricted ELF, largest gap {worst:e}");
    assert!(worst < 1e-6, "ELF differs by {worst:e}");
}

#[test]
fn a_rotated_water_has_the_rotated_elf() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let a = water(&ctx, &water_positions());
    let state_a = a
        .kohn_sham("lda", [4, 4], false, &Default::default())
        .unwrap();
    // (x, y, z) -> (y, z, x): the grid maps onto itself.
    let rotated = water_positions().map(|[x, y, z]| [y, z, x]);
    let b = water(&ctx, &rotated);
    let state_b = b
        .kohn_sham("lda", [4, 4], false, &Default::default())
        .unwrap();
    let n = POINTS;
    for quantity in ["kinetic_energy_density", "elf"] {
        let fa = sample(&a, &state_a, quantity);
        let fb = sample(&b, &state_b, quantity);
        let (va, vb) = (fa.field.values.as_slice(), fb.field.values.as_slice());
        let mut worst = 0f64;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    // B at (x, y, z) = (i, j, k) is A at (a_x, a_y, a_z) = (k, i, j).
                    let from_b = vb[(i * n + j) * n + k];
                    let from_a = va[(k * n + i) * n + j];
                    worst = worst.max((from_b - from_a).abs());
                }
            }
        }
        println!("water rotated, {quantity}: largest gap {worst:e}");
        assert!(
            worst < 1e-5,
            "{quantity} differs by {worst:e} after a rotation"
        );
    }
}

#[test]
fn the_fields_are_bit_identical_at_one_and_four_threads() {
    let fields = |threads: usize| {
        let ctx = Context::new(Some(threads), 512 << 20).unwrap();
        let integrals = water(&ctx, &water_positions());
        let state = integrals
            .kohn_sham("lda", [4, 4], false, &Default::default())
            .unwrap();
        ["kinetic_energy_density", "elf"].map(|quantity| {
            sample(&integrals, &state, quantity)
                .field
                .values
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        })
    };
    assert_eq!(fields(1), fields(4));
}

#[test]
fn a_periodic_grid_and_an_unknown_quantity_are_refused() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = hydrogen(&ctx);
    let state = integrals
        .kohn_sham("lda", [1, 1], false, &Default::default())
        .unwrap();
    assert!(kinetic::sample(&integrals, &state, &integrals.grid, "stress_tensor").is_err());
    let h = STEP * ANGSTROM;
    let periodic = SpatialGrid::new(
        [POINTS; 3],
        [0.; 3],
        [h, 0., 0., 0., h, 0., 0., 0., h],
        true,
    )
    .unwrap();
    assert!(kinetic::sample(&integrals, &state, &periodic, "elf").is_err());
}

#[test]
fn every_quantity_has_its_units_and_an_unknown_one_has_none() {
    use mandacaru_molecular::observables::field_units;
    for (quantity, units) in [
        ("density", "e/Bohr^3"),
        ("reference_density", "e/Bohr^3"),
        ("difference_density", "e/Bohr^3"),
        ("natural_orbital", "Bohr^-3/2"),
        ("kinetic_energy_density", "Ha/Bohr^3"),
        ("elf", "dimensionless"),
    ] {
        assert_eq!(field_units(quantity).unwrap(), units);
    }
    assert!(field_units("stress_tensor").is_err());
}

#[test]
fn the_integral_of_an_elf_is_undefined_not_a_number_to_quote() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = hydrogen(&ctx);
    let state = integrals
        .kohn_sham("lda", [1, 1], false, &Default::default())
        .unwrap();
    let elf = kinetic::sample(&integrals, &state, &integrals.grid, "elf").unwrap();
    assert!(elf.integral.is_nan());
    assert!(elf.norm.is_finite());
    let tau = kinetic::sample(
        &integrals,
        &state,
        &integrals.grid,
        "kinetic_energy_density",
    )
    .unwrap();
    assert!(tau.integral.is_finite() && tau.integral > 0.);
}
