//! Analytic PAW-LCAO forces on molecules of the shipped dataset library: water
//! (partial core of oxygen, a p shell with d polarization), lithium hydride (the
//! closed-1s core exchange of lithium) and the OH radical (an open shell).
//!
//! The references are the retired fixed-density Richardson difference
//! (`fixed_density_derivative`), the per-term oracles at fixed atomic-orbital
//! density, and reconverged total energies. The library is
//! `$MANDACARU_PAW_PATH`; a missing one FAILS the test.
mod paw_forces_support;
mod paw_molecular_support;

use mandacaru_core::{
    molecular::{MeanField, MolecularIntegrals, ScfOptions},
    paw::molecular::Arrays,
    Context,
};
use paw_forces_support::{ao_state, by_term, fixed_density_derivative, moved, term_derivatives};
use paw_molecular_support::{analytic_shells, dataset, molecule, rigid};

const TO_EV: f64 = 27.211386245988 / 0.529177210903;
const WATER: [[f64; 3]; 3] = [
    [0.11, 0.07, 0.12],
    [1.55, 0.04, -0.93],
    [-1.43, -0.05, -0.97],
];
const OH: [[f64; 3]; 2] = [[0.06, -0.04, 0.10], [0.13, 0.05, 1.88]];
const N2: [[f64; 3]; 2] = [[0.05, -0.03, -1.04], [-0.02, 0.06, 1.09]];
const O2: [[f64; 3]; 2] = [[0.04, -0.05, -1.15], [0.01, 0.03, 1.14]];
const CH4: [[f64; 3]; 5] = [
    [0.03, -0.02, 0.05],
    [1.45, 0.05, 1.12],
    [-1.43, -0.04, 1.14],
    [-0.02, 1.62, -1.05],
    [0.04, -1.58, -1.08],
];
const LIH: [[f64; 3]; 2] = [[0.04, -0.06, -0.08], [0.09, 0.03, 3.07]];

fn build(
    ctx: &Context,
    set: &str,
    elements: &[&str],
    numbers: &[u8],
    positions: &[[f64; 3]],
    shells: &[usize],
) -> MolecularIntegrals {
    build_on(ctx, set, elements, numbers, positions, shells, 0.5)
}
fn build_on(
    ctx: &Context,
    set: &str,
    elements: &[&str],
    numbers: &[u8],
    positions: &[[f64; 3]],
    shells: &[usize],
    spacing: f64,
) -> MolecularIntegrals {
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    let mut atoms = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    for element in elements {
        let index = seen.iter().position(|s| s == element).unwrap_or_else(|| {
            let data = dataset::read(ctx, set, element);
            species.push(dataset::species(ctx, &mut arrays, &data));
            seen.push(element);
            seen.len() - 1
        });
        atoms.push(index);
    }
    molecule(
        ctx,
        numbers,
        positions,
        12.,
        spacing,
        (species, atoms, arrays),
        "raw",
        &analytic_shells(shells),
    )
}
fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        max_iterations: 400,
        ..Default::default()
    }
}
#[derive(Clone, Copy)]
enum Method {
    Hf(&'static str),
    Ks(&'static str),
}
fn solve(integrals: &MolecularIntegrals, method: Method, particles: [usize; 2]) -> MeanField {
    let state = match method {
        Method::Hf(kind) => integrals.mean_field(kind, particles, &options()).unwrap(),
        Method::Ks(name) => integrals
            .kohn_sham(name, particles, particles[0] != particles[1], &options())
            .unwrap(),
    };
    assert!(state.converged, "SCF did not converge");
    state
}
/// Largest differences (eV/A) from the retired expression and from reconverged
/// total energies over `components`; the reconverged check is made on `scf`.
fn check(
    label: &str,
    base: &MolecularIntegrals,
    method: Method,
    particles: [usize; 2],
    components: &[(usize, usize)],
    scf: &[(usize, usize)],
    tolerance_ev: f64,
) {
    let state = solve(base, method, particles);
    let gradient = base.gradient(&state).unwrap();
    let (mut retired_worst, mut scf_worst) = (0f64, 0f64);
    for &(atom, axis) in components {
        let (retired, _) = fixed_density_derivative(base, &state, atom, axis);
        let analytic = gradient.total.as_slice()[3 * atom + axis];
        retired_worst = retired_worst.max((analytic - retired).abs() * TO_EV);
    }
    for &(atom, axis) in scf {
        let energy = |delta: f64| {
            let x = base.at_geometry(moved(base, atom, axis, delta)).unwrap();
            solve(&x, method, particles).free_energy() + x.nuclear
        };
        let h = 1e-3;
        let coarse = (energy(h) - energy(-h)) / (2. * h);
        let fine = (energy(0.5 * h) - energy(-0.5 * h)) / h;
        let reference = (4. * fine - coarse) / 3.;
        scf_worst =
            scf_worst.max((gradient.total.as_slice()[3 * atom + axis] - reference).abs() * TO_EV);
    }
    let net: Vec<f64> = (0..3)
        .map(|a| {
            (0..base.geometry.numbers().len())
                .map(|i| gradient.total.as_slice()[3 * i + a])
                .sum::<f64>()
                * TO_EV
        })
        .collect();
    println!(
        "{label}: max |F - F_retired| = {retired_worst:.3e} eV/A, max |F - F_scf| = {scf_worst:.3e} eV/A, \
         net force {net:?} eV/A, stationarity {:.2e}, max |F| = {:.3} eV/A",
        gradient.stationarity.unwrap(),
        gradient.total.as_slice().iter().fold(0f64, |a, v| a.max(v.abs())) * TO_EV
    );
    assert!(
        retired_worst.is_finite() && retired_worst < tolerance_ev,
        "{label}: {retired_worst:.3e}"
    );
    assert!(
        scf_worst.is_finite() && scf_worst < tolerance_ev,
        "{label}: {scf_worst:.3e}"
    );
}

/// Neutral lithium hydride (one valence electron per atom, `[1, 1]`) is the ground state the
/// `[2, 2]` gate above is not (that is LiH with charge -2). Measured 2026-11-15 (`pbe-sr`, 3 threads): the
/// HSE06 SCF converges to 1e-12 in 11 iterations and to 1e-10 in 9, on this geometry and on
/// every displacement of the excited-state gates, restricted and unrestricted. The iteration
/// cap here is what a regression (stagnating DIIS, a hybrid Fock that is not the derivative of
/// its energy) would hit, in a minute instead of the half hour of the 400-iteration budget of
/// `options` (every start, its level-shifted retry and the annealing run that long).
#[test]
fn neutral_lithium_hydride_hse06_converges_in_a_few_iterations() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let lih = build(&ctx, "pbe-sr", &["Li", "H"], &[3, 1], &LIH, &[0, 1]);
        let capped = ScfOptions {
            tolerance: 1e-12,
            max_iterations: 30,
            ..options()
        };
        let state = lih.kohn_sham("hse06", [1, 1], false, &capped).unwrap();
        assert!(state.converged, "{} iterations", state.iterations.len());
        assert!(state.aufbau_inversion.is_none());
    }
    assert_eq!(ctx.memory_used(), 0);
}

