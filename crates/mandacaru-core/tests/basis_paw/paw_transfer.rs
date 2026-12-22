//! T0 (G-transfer): the frozen-core PAW atom by radial self-consistent field
//! (`mandacaru_paw::validate::transfer`) against the all-electron radial atom of the generator.
//! A carbon file generated here carries the numbers of the 2026-12-17 measurement: its levels at
//! the reference are the stored ones, the exact one-center terms of the crystal engine bring the
//! 2s2 2p2 to 2s2 2p1 energy to 0.1 meV of the all-electron atom where the linearized terms of
//! the dataset are 40 meV off, and an attached electron the PBE atom does not bind is not a
//! measurement.
use mandacaru_math::Context;
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::generate::{
    generate,
    recipe::{Nlcc, Recipe},
    request::{resolve, Overrides},
};
use mandacaru_paw::record::Family;
use mandacaru_paw::record::PawDataset;
use mandacaru_paw::validate::report::Status;
use mandacaru_paw::validate::transfer::{
    all_electron_energy, bound_mev, configurations, rows, RadialAtom, STRIDE,
};
use std::collections::BTreeMap;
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

#[test]
fn every_library_element_with_a_bound_has_a_reference_and_two_changes_and_silicon_passes_them() {
    // The elements of the order of 2026-12-20: an excitation and a cation over the reference, the
    // sp elements bound at 10 meV and the d elements (Ti, Zn) at 25 meV.
    for symbol in [
        "H", "C", "N", "O", "F", "Si", "Al", "Mg", "Na", "Ga", "As", "Ti", "Zn", "Fe", "Ni", "Cu",
    ] {
        let configs = configurations(symbol);
        assert!(
            configs.len() >= 2,
            "{symbol}: {} configurations",
            configs.len()
        );
        let bound = bound_mev(symbol).unwrap();
        assert_eq!(
            bound,
            if ["Ti", "Zn", "Fe", "Ni", "Cu"].contains(&symbol) {
                25.
            } else {
                10.
            }
        );
    }
    let ctx = context();
    // The recipe of the shipped silicon record (the radii, local radius, q_cut, offset, Bessel
    // count, smooth core and second references the library file was built from).
    let overrides = Overrides {
        cutoff_table: Some(BTreeMap::from([
            (0, 2.199_895),
            (1, 2.199_895),
            (2, 2.199_895),
        ])),
        r_cut_local: Some(1.979_906),
        local_shift: Some(0.),
        q_cut: Some(5.),
        energy_offset: Some(1.),
        norm_deficit: Some(Some(0.)),
        n_bessel: Some(8),
        nlcc: Some(Nlcc::Radius(2.199_895)),
        semicore_subshells: Some(Vec::new()),
        extra_l: Some(1),
        extra_anchor: Some(0.),
        second_reference: Some(BTreeMap::from([(0, 0.603_114), (1, 0.849_971)])),
        ..Default::default()
    };
    let (recipe, _) = resolve("Si", Family::PawLcao, "pbe", "scalar", overrides).unwrap();
    let silicon = generate(&ctx, &recipe).unwrap().dataset;
    let rows = rows(&ctx, &silicon).unwrap();
    assert_eq!(rows.len(), 2, "excitation and ionization");
    for row in &rows {
        assert_eq!(row.status, Status::Pass, "{}", row.line());
    }
}
