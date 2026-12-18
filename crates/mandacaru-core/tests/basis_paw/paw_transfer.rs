//! T0 (G-transfer): the frozen-core PAW atom by radial self-consistent field
//! (`mandacaru_paw::validate::transfer`) against the all-electron radial atom of the generator.
//! A carbon file generated here carries the numbers of the 2026-12-17 measurement: its levels at
//! the reference are the stored ones, the exact one-center terms of the crystal engine bring the
//! 2s2 2p2 to 2s2 2p1 energy to 0.1 meV of the all-electron atom where the linearized terms of
//! the dataset are 40 meV off, and an attached electron the PBE atom does not bind is not a
//! measurement.
use mandacaru_math::Context;
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::generate::{generate, recipe::Recipe};
use mandacaru_paw::record::PawDataset;
use mandacaru_paw::validate::report::Status;
use mandacaru_paw::validate::transfer::{
    all_electron_energy, configurations, rows, RadialAtom, STRIDE,
};
use std::sync::OnceLock;

const HARTREE_MEV: f64 = 27_211.386_245_988;

fn context() -> Context {
    Context::new(Some(2), 2usize << 30).unwrap()
}

fn carbon() -> &'static PawDataset {
    static CARBON: OnceLock<PawDataset> = OnceLock::new();
    CARBON.get_or_init(|| {
        let recipe = Recipe::for_dataset("C", "pbe", Treatment::Scalar).unwrap();
        generate(&context(), &recipe).unwrap().dataset
    })
}

#[test]
fn the_radial_atom_reproduces_the_reference_levels_it_was_generated_on() {
    let ctx = context();
    let ds = carbon();
    let atom = RadialAtom::new(&ctx, ds, true, STRIDE).unwrap();
    let converged = atom.solve(&ctx, &atom.reference_shells()).unwrap();
    assert_eq!(converged.levels.len(), 2, "2s and 2p");
    let core = ds.core_states.as_ref().unwrap();
    for level in &converged.levels {
        let first = level.l + 1 + core.iter().filter(|c| c.l == level.l).count() as u32;
        let stored = ds.channels[&level.l].reference_energies.data()[(level.n - first) as usize];
        assert!(
            // The finite-difference error of the radial equation on the generation grid (3e-5 Ha).
            (level.energy - stored).abs() < 1e-4,
            "n={} l={}: {} against {stored}",
            level.n,
            level.l,
            level.energy
        );
        assert!(
            (level.terms.total() - level.energy).abs() < 1e-9,
            "the terms of the eigenvalue sum to it"
        );
    }
}

#[test]
fn the_exact_one_center_terms_carry_the_carbon_ionization_to_the_all_electron_atom() {
    let ctx = context();
    let ds = carbon();
    let configs = configurations("C");
    let (neutral, cation) = (&configs[0], &configs[2]);
    let reference = all_electron_energy(&ctx, ds, neutral).unwrap();
    let ae = all_electron_energy(&ctx, ds, cation).unwrap() - reference;
    let error = |exact: bool| -> f64 {
        let atom = RadialAtom::new(&ctx, ds, exact, STRIDE).unwrap();
        let paw = atom.difference(&ctx, neutral, cation).unwrap();
        assert!(paw.bound);
        (paw.energy - ae) * HARTREE_MEV
    };
    let (exact, linear) = (error(true), error(false));
    assert!(exact.abs() < 2., "exact terms: {exact} meV");
    assert!(
        linear.abs() > 10. && linear.abs() > 5. * exact.abs(),
        "linear terms: {linear} meV, exact {exact} meV"
    );
}

#[test]
fn the_transfer_rows_pass_for_carbon_and_skip_the_anion_the_box_would_bind() {
    let ctx = context();
    let rows = rows(&ctx, carbon()).unwrap();
    assert_eq!(rows.len(), 3, "excitation, ionization, attachment");
    assert!(rows.iter().all(|r| r.gate == "T0"));
    for row in &rows[..2] {
        assert_eq!(row.status, Status::Pass, "{}", row.line());
    }
    assert_eq!(rows[2].status, Status::NotApplicable, "{}", rows[2].line());
}
