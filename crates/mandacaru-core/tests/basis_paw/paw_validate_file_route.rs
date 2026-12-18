//! A stored file is validated against the atom its generator solved: `validate` on a record read
//! from a file solves the reference atom again from the record (element, functional,
//! relativity), and that atom must be the generator's own, including the potential it solved the
//! relativistic equation with at the nodes of its mapped grid (`Atom::mapped_screening`). An atom
//! without it scatters differently from the one the file was fitted to (the s channel of a heavy
//! atom near the nucleus), so a file that was generated on the atom would fail its G3 gate.
use crate::paw_validate_support::{build_report, context, good, request, row};
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::{
    diagnose::reference::reference_atom, generate::recipe::Recipe,
    generate::reference::solve_reference, validate::validate, validate::Options,
};

#[test]
fn the_atom_a_file_is_validated_on_is_the_atom_its_generator_solved() {
    let ctx = context();
    let dataset = good(&ctx);
    let validated = reference_atom(&ctx, &dataset).unwrap();
    let generated = solve_reference(&ctx, &request("Li").0).unwrap();
    let screening = validated
        .mapped_screening()
        .expect("the reference atom of a file carries its screening");
    let own = generated.mapped_screening().unwrap();
    assert!(screening
        .iter()
        .zip(own)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_eq!(validated.energy.to_bits(), generated.energy.to_bits());
    assert_eq!(validated.eigenvalues.len(), generated.eigenvalues.len());
    assert!(validated
        .eigenvalues
        .iter()
        .zip(&generated.eigenvalues)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn a_file_read_alone_scatters_as_the_generator_measured_it() {
    let ctx = context();
    let report = validate(&ctx, &good(&ctx), &Options::default()).unwrap();
    let alone = row(&report, "G3", "near").value.unwrap();
    let built = row(build_report(), "G3", "near").value.unwrap();
    assert_eq!(alone.to_bits(), built.to_bits(), "{alone} against {built}");
}

#[test]
fn the_recipe_of_a_stored_heavy_file_is_the_generators() {
    // The elements whose s channel scatters near the nucleus: a file's recipe is rebuilt from its
    // symbol, functional and relativity, and must be the one the generator started from.
    for symbol in ["Cu", "Zn", "Ag", "Au"] {
        let (generated, _) = request(symbol);
        let rebuilt = Recipe::for_dataset(symbol, "lda", Treatment::Scalar).unwrap();
        assert_eq!(rebuilt, generated, "{symbol}");
    }
}
