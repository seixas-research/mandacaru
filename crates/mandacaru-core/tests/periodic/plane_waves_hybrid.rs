//! The screened hybrid HSE06 on plane waves: H2 in a small periodic box (bound, a gap above PBE's, a negative
//! exchange energy) and silicon at Gamma (converged at both precisions, a Hermitian exchange
//! operator), with their forces and stress, and H2 alone in a box with the screened interaction of open space. The reduced meshes, the band path and the rVV10 pairing are in `plane_waves_hybrid_reduced`, `_bands` and `_rvv10`.

use crate::setup_support::{self, Spec};
use mandacaru_math::{fft::Fft3, Context};
use mandacaru_periodic::{
    plane_waves::{
        self, build_exchange, species_tables, Basis, Divergence, PlaneWaveResult, Projections,
        Request,
    },
    real::PeriodicReal,
    screened_exchange::ExxDivTreatment,
    setup::{parse::create_medium_setup, PeriodicSetup},
    Crystal, Options,
};
use nalgebra::Matrix3;

const EV: f64 = 27.211386245988;
/// Low on purpose: the semilocal part of HSE06 integrates a screened exchange hole at every grid point
/// of every iteration (about 130 us per point), so the grid is kept to a few thousand points.
const CUTOFF: f64 = 5.;

/// Hydrogen atoms in a cubic box of 8 Bohr on the Gamma point: two, `separation` Bohr apart
/// along `z`, or one spin-polarized atom.
fn hydrogen<R: PeriodicReal>(
    ctx: &Context,
    functional: &'static str,
    separation: Option<f64>,
) -> (PeriodicSetup, Crystal<R>) {
    let side = 8.;
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = functional;
    spec.lattice = Matrix3::identity() * side;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    match separation {
        Some(d) => {
            spec.symbols = vec!["H", "H"];
            spec.fractional = vec![
                [0.5, 0.5, 0.5 - 0.5 * d / side],
                [0.5, 0.5, 0.5 + 0.5 * d / side],
            ];
            spec.moments = vec![0.; 2];
        }
        None => {
            spec.symbols = vec!["H"];
            spec.fractional = vec![[0.5; 3]];
            spec.moments = vec![1.];
            spec.spin = true;
        }
    }
    medium(ctx, &spec)
}

/// Silicon (two atoms) at Gamma with the grid of `cutoff`.
fn silicon<R: PeriodicReal>(
    ctx: &Context,
    functional: &'static str,
    cutoff: f64,
) -> (PeriodicSetup, Crystal<R>) {
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = functional;
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, cutoff).unwrap();
    medium(ctx, &spec)
}

fn medium<R: PeriodicReal>(ctx: &Context, spec: &Spec) -> (PeriodicSetup, Crystal<R>) {
    let (input, datasets) = spec.input(ctx);
    let setup = create_medium_setup(ctx, input, datasets).unwrap();
    let crystal = setup.medium_in::<R>(ctx).unwrap();
    (setup, crystal)
}

fn options(tolerance: f64, density: f64) -> Options {
    Options {
        tolerance,
        density_tolerance: density,
        max_iterations: 80,
        width: 0.02 / EV,
        exxdiv_treatment: ExxDivTreatment::GygiBaldereschi,
        ..Options::default()
    }
}

fn request(cutoff: f64, bands: Option<usize>) -> Request {
    Request {
        cutoff,
        bands,
        forces: false,
        stress: false,
    }
}

fn solve<R: PeriodicReal>(
    setup: &PeriodicSetup,
    crystal: &Crystal<R>,
    cutoff: f64,
    bands: Option<usize>,
    tolerance: f64,
) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let result = plane_waves::solve(
        setup,
        crystal,
        &request(cutoff, bands),
        &options(tolerance, 100. * tolerance),
    )
    .unwrap();
    assert!(result.converged, "the hybrid SCF did not converge");
    result
}

#[test]
fn hse06_h2_is_bound_against_two_spin_polarized_atoms_in_the_same_box() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, crystal) = hydrogen::<f64>(&ctx, "hse06", Some(1.45));
    let molecule = solve(&setup, &crystal, CUTOFF, Some(2), 1e-6).energy;
    let (setup, crystal) = hydrogen::<f64>(&ctx, "hse06", None);
    let atom = solve(&setup, &crystal, CUTOFF, Some(1), 1e-6).energy;
    println!(
        "HSE06 H2 {molecule:.6} Ha, H atom {atom:.6} Ha: binding {:.3} eV",
        (2. * atom - molecule) * EV
    );
    assert!(molecule < 2. * atom - 0.05, "{molecule} against {atom}");
}

#[test]
fn hse06_h2_has_a_negative_exchange_energy_and_a_gap_above_pbe() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, crystal) = hydrogen::<f64>(&ctx, "pbe", Some(1.45));
    let pbe = solve(&setup, &crystal, CUTOFF, Some(2), 1e-6);
    let (setup, crystal) = hydrogen::<f64>(&ctx, "hse06", Some(1.45));
    let hse = solve(&setup, &crystal, CUTOFF, Some(2), 1e-6);
    let gap = |r: &PlaneWaveResult<f64>| (r.eigenvalues[0][1] - r.eigenvalues[0][0]) * EV;
    println!(
        "H2 gap: PBE {:.3} eV, HSE06 {:.3} eV; exact exchange {:.5} Ha",
        gap(&pbe),
        gap(&hse),
        hse.exchange_energy
    );
    assert!(hse.exchange_energy < -0.05, "{}", hse.exchange_energy);
    assert_eq!(pbe.exchange_energy, 0.);
    assert!(gap(&hse) > gap(&pbe) + 0.3);
}

#[test]
fn hse06_silicon_at_gamma_converges_with_a_hermitian_exchange_operator() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 5.;
    let (setup, crystal) = silicon::<f64>(&ctx, "hse06", cutoff);
    let result = solve(&setup, &crystal, cutoff, None, 1e-6);
    let (setup_pbe, crystal_pbe) = silicon::<f64>(&ctx, "pbe", cutoff);
    let pbe = solve(&setup_pbe, &crystal_pbe, cutoff, None, 1e-6);
    let gap = |r: &PlaneWaveResult<f64>| (r.eigenvalues[0][4] - r.eigenvalues[0][3]) * EV;
    println!(
        "Si Gamma: gap PBE {:.3} eV, HSE06 {:.3} eV, exchange {:.5} Ha",
        gap(&pbe),
        gap(&result),
        result.exchange_energy
    );
    assert!(result.exchange_energy < 0.);
    assert!(gap(&result) > gap(&pbe) + 0.1);
    // The exchange operator of the converged states.
    let basis = Basis::<f64>::new(&ctx, &setup, cutoff).unwrap();
    let tables = species_tables(&ctx, &setup, &basis).unwrap();
    let projections = Projections::new(&ctx, &setup, &basis, &tables).unwrap();
    let mut fft = Fft3::<f64>::new(&ctx, crystal.grid.index.shape()).unwrap();
    let fock = build_exchange(
        &crystal,
        &basis,
        &projections,
        &mut fft,
        &result.states,
        &result.occupations,
        Divergence::Periodic(ExxDivTreatment::GygiBaldereschi),
    )
    .unwrap();
    println!("asymmetry of X^+ K X: {:.2e}", fock.asymmetry);
    assert!(fock.asymmetry < 1e-10, "{}", fock.asymmetry);
    assert!(fock.energy() < 0.);
}

#[test]
fn hse06_silicon_at_gamma_converges_at_single_precision_near_double() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 5.;
    let (setup, crystal) = silicon::<f64>(&ctx, "hse06", cutoff);
    let wide = solve(&setup, &crystal, cutoff, None, 1e-6);
    let (setup, crystal) = silicon::<f32>(&ctx, "hse06", cutoff);
    let narrow = solve(&setup, &crystal, cutoff, None, 1e-4);
    let difference = (f64::from(narrow.energy) - wide.energy).abs();
    println!(
        "HSE06 Si Gamma: f64 {:.7} Ha, f32 differs by {difference:.2e}",
        wide.energy
    );
    assert!(difference < 2e-3, "{difference}");
}

#[test]
fn hse06_force_on_a_stretched_bond_restores_it_and_the_pair_sums_to_zero() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, crystal) = hydrogen::<f64>(&ctx, "hse06", Some(1.9));
    let asked = Request {
        cutoff: CUTOFF,
        bands: Some(2),
        forces: true,
        stress: false,
    };
    let result = plane_waves::solve(&setup, &crystal, &asked, &options(1e-6, 1e-4)).unwrap();
    assert!(result.converged);
    let forces = result.forces.unwrap();
    println!(
        "HSE06 forces on a stretched H2 (1.9 Bohr): {forces:?}, energy {:.6}",
        result.energy
    );
    // The first atom sits at the lower z: a restoring force pulls it up, the second down.
    assert!(forces[0][2] > 0.02 && forces[1][2] < -0.02);
    assert!((forces[0][2] + forces[1][2]).abs() < 5e-3);
    assert!(forces[0][0].abs() < 5e-3 && forces[0][1].abs() < 5e-3);
}

/// The forces and the stress of the stretched H2 molecule (1.9 Bohr) at the precision `R`.
fn bond<R: PeriodicReal>(ctx: &Context, tolerance: f64) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let (setup, crystal) = hydrogen::<R>(ctx, "hse06", Some(1.9));
    let asked = Request {
        cutoff: CUTOFF,
        bands: Some(2),
        forces: true,
        stress: true,
    };
    let result = plane_waves::solve(
        &setup,
        &crystal,
        &asked,
        &options(tolerance, 100. * tolerance),
    )
    .unwrap();
    assert!(result.converged);
    result
}

#[test]
fn hse06_stress_of_the_molecule_has_the_symmetry_of_its_axis() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let result = bond::<f64>(&ctx, 1e-6);
    let sigma = result.stress.unwrap();
    println!("HSE06 stress of a stretched H2: {sigma:?}");
    // Along the bond the box is compressed by the molecule differently from across it, and the
    // two perpendicular axes are the same.
    assert!((sigma[0][0] - sigma[1][1]).abs() < 1e-7);
    assert!((sigma[0][0] - sigma[2][2]).abs() > 1e-5);
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        assert!(sigma[a][b].abs() < 1e-8 && (sigma[a][b] - sigma[b][a]).abs() < 1e-12);
    }
}

#[test]
fn hse06_forces_and_stress_at_single_precision_follow_double() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let wide = bond::<f64>(&ctx, 1e-6);
    let narrow = bond::<f32>(&ctx, 1e-4);
    let (wf, nf) = (wide.forces.unwrap(), narrow.forces.unwrap());
    let (ws, ns) = (wide.stress.unwrap(), narrow.stress.unwrap());
    let force = (f64::from(nf[1][2]) - wf[1][2]).abs();
    let stress = (0..3)
        .map(|a| (f64::from(ns[a][a]) - ws[a][a]).abs())
        .fold(0., f64::max);
    println!("HSE06 H2 f32 against f64: force {force:.2e} Ha/Bohr, stress {stress:.2e} Ha/Bohr^3");
    assert!(force < 2e-3, "{force}");
    assert!(stress < 2e-5, "{stress}");
}

#[test]
fn hse06_spin_polarized_atom_has_no_force_and_an_isotropic_stress() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, crystal) = hydrogen::<f64>(&ctx, "hse06", None);
    let asked = Request {
        cutoff: CUTOFF,
        bands: Some(1),
        forces: true,
        stress: true,
    };
    let result = plane_waves::solve(&setup, &crystal, &asked, &options(1e-6, 1e-4)).unwrap();
    assert!(result.converged);
    let force = result.forces.unwrap()[0];
    let sigma = result.stress.unwrap();
    println!("HSE06 spin-polarized H atom: force {force:?}, stress {sigma:?}");
    assert!(force.iter().all(|f| f.abs() < 1e-5));
    assert!((sigma[0][0] - sigma[1][1]).abs() < 1e-8 && (sigma[0][0] - sigma[2][2]).abs() < 1e-8);
    assert!(sigma[0][0].abs() > 1e-6, "an atom in a box under a stress");
}

/// H2 alone in a box of 15 Bohr (the box rule: twice the extent of the pair plus its tails) with the
/// screened interaction of open space, `solve` of the sphere and grid exchange together.
fn isolated_h2(functional: &'static str, tolerance: f64) -> PlaneWaveResult<f64> {
    isolated_h2_at::<f64>(functional, tolerance)
}

/// [`isolated_h2`] at the precision `R`.
fn isolated_h2_at<R: PeriodicReal>(functional: &'static str, tolerance: f64) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let side = 15.;
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = functional;
    spec.lattice = Matrix3::identity() * side;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, 3.).unwrap();
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec.symbols = vec!["H", "H"];
    spec.fractional = vec![
        [0.5, 0.5, 0.5 - 0.5 * 1.4 / side],
        [0.5, 0.5, 0.5 + 0.5 * 1.4 / side],
    ];
    spec.moments = vec![0.; 2];
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets)
        .unwrap()
        .with_open_boundaries()
        .unwrap();
    let crystal = setup.medium_in::<R>(&ctx).unwrap();
    let asked = request(3., Some(1));
    let result = plane_waves::solve(
        &setup,
        &crystal,
        &asked,
        &options(tolerance, 100. * tolerance),
    )
    .unwrap();
    assert!(result.converged);
    result
}

#[test]
fn hse06_isolated_h2_lowers_the_energy_with_the_screened_interaction_of_open_space() {
    let pbe = isolated_h2("pbe", 1e-5);
    let hse = isolated_h2("hse06", 1e-5);
    let shift = (hse.energy - pbe.energy) * EV;
    println!(
        "isolated H2 (15 Bohr box): HSE06 - PBE {shift:.1} eV, exchange {:.5} Ha",
        hse.exchange_energy
    );
    assert!(hse.exchange_energy < -0.05);
    // A hybrid lowers the energy of H2 (about -0.1 eV against the semilocal total); the periodic
    // images of an 8 Bohr box with the uncut kernel give the opposite sign (+0.09 eV).
    assert!(shift < -0.05 && shift > -0.3, "{shift}");
}

#[test]
fn hse06_isolated_h2_in_float32_is_the_float64_one_to_its_rounding() {
    // The open-space exchange (the screened Hockney solve on the box) runs in the scalar of the
    // crystal: the float32 energy and exchange are the float64 ones to float32 rounding.
    let wide = isolated_h2_at::<f64>("hse06", 1e-5);
    let narrow = isolated_h2_at::<f32>("hse06", 1e-4);
    let energy = f64::from(narrow.energy) - wide.energy;
    let exchange = f64::from(narrow.exchange_energy) - wide.exchange_energy;
    println!(
        "isolated H2 HSE06 float32 against float64: energy {energy:.2e} Ha, exchange {exchange:.2e} Ha"
    );
    assert!(
        energy.abs() < 4e-4 && exchange.abs() < 4e-4,
        "{energy} {exchange}"
    );
}
