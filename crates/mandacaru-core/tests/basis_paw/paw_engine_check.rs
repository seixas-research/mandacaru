//! G15, the engine check of a PAW-LCAO file (`mandacaru_core::engine_check`): the neutral atom
//! and the hydride run through the molecular Kohn-Sham engine at the grid spacings of a
//! calculation. The file that the SCF refused (carbon with a nearly singular projector overlap)
//! fails it; a plain file passes; the drift rows are gated against a reference file's.
use mandacaru_core::engine_check::{drift_row, engine_rows, unpaired};
use mandacaru_math::Context;
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::generate::{
    generate, generate_with_atom,
    recipe::Recipe,
    reference::solve_reference,
    request::{resolve, Overrides},
};
use mandacaru_paw::record::{Family, PawDataset};
use mandacaru_paw::validate::report::Status;

fn context() -> Context {
    Context::new(Some(2), 2usize << 30).unwrap()
}

fn plain(ctx: &Context, symbol: &str) -> PawDataset {
    let recipe = Recipe::for_dataset(symbol, "pbe", Treatment::Scalar).unwrap();
    generate(ctx, &recipe).unwrap().dataset
}

#[test]
fn g15_a_file_the_scf_refuses_fails_the_atom_row_though_every_atom_gate_passed_it() {
    let ctx = context();
    // Carbon with a third s reference at +1 Ha and the zero norm deficit it needs: three nearly
    // parallel s projectors, the transposition asymmetry of the sphere terms 2e-11 Ha.
    let overrides = Overrides {
        extra_anchor: Some(0.25),
        third_reference: Some(1.0),
        norm_deficit: Some(Some(0.0)),
        ..Overrides::default()
    };
    let (recipe, _) = resolve("C", Family::PawLcao, "pbe", "scalar", overrides).unwrap();
    let atom = solve_reference(&ctx, &recipe).unwrap();
    let carbon = generate_with_atom(&ctx, &recipe, &atom).unwrap().dataset;
    assert_eq!(unpaired(&carbon), 2);
    let hydrogen = plain(&ctx, "H");
    let rows = engine_rows(&ctx, &carbon, None, &hydrogen, "pbe");
    let converge = rows
        .iter()
        .find(|r| r.check.contains("the neutral atom converges"))
        .unwrap();
    assert_eq!(converge.status, Status::Fail, "{}", converge.line());
    assert_eq!(
        converge.value,
        Some(3.0),
        "the atom fails at every spacing: {}",
        converge.detail
    );
    assert!(
        converge.detail.contains("Hermitian eigensolver"),
        "{}",
        converge.detail
    );
    // With no atom energy the drift rows cannot be evaluated.
    assert!(rows
        .iter()
        .filter(|r| r.check.contains("drift"))
        .all(|r| r.status == Status::Unevaluated));
}

#[test]
fn g15_a_plain_file_converges_at_every_spacing_and_as_a_hydride() {
    let ctx = context();
    let hydrogen = plain(&ctx, "H");
    assert_eq!(unpaired(&hydrogen), 1);
    // The hydrogen dimer is the check of hydrogen itself.
    let rows = engine_rows(&ctx, &hydrogen, None, &hydrogen, "pbe");
    for row in &rows {
        assert!(!row.status.refuses(), "{}", row.line());
    }
    let converge = rows
        .iter()
        .find(|r| r.check.contains("the neutral atom converges"))
        .unwrap();
    assert_eq!(converge.status, Status::Pass, "{}", converge.line());
    let hydride = rows.iter().find(|r| r.check.contains("hydride")).unwrap();
    assert_eq!(hydride.status, Status::Pass, "{}", hydride.line());
    // With no reference file the drifts are reported, with a value.
    let drifts: Vec<_> = rows.iter().filter(|r| r.check.contains("drift")).collect();
    assert_eq!(drifts.len(), 2);
    assert!(drifts
        .iter()
        .all(|r| r.status == Status::Reported && r.value.is_some()));
}

#[test]
fn g15_the_drift_is_gated_against_the_reference_files_within_a_floor() {
    // The measured drifts of nitrogen (eV, 0.25 to 0.15 A): v4 0.164; zero norm deficit 0.363.
    assert_eq!(
        drift_row("0.25 to 0.15 A", Some(-0.363), Some(0.164)).status,
        Status::Fail
    );
    assert_eq!(
        drift_row("0.25 to 0.15 A", Some(0.150), Some(-0.164)).status,
        Status::Pass
    );
    // A drift within 5 percent of the reference's is the same drift (Mn pbe: 0.3527 against 0.3518 eV).
    assert_eq!(
        drift_row("0.20 to 0.15 A", Some(0.3527), Some(0.3518)).status,
        Status::Pass
    );
    assert_eq!(
        drift_row("0.20 to 0.15 A", Some(0.40), Some(0.3518)).status,
        Status::Fail
    );
    // A drift under the floor passes whatever the reference's (hydrogen: 0.002 eV).
    assert_eq!(
        drift_row("0.20 to 0.15 A", Some(0.04), Some(0.002)).status,
        Status::Pass
    );
    assert_eq!(
        drift_row("0.20 to 0.15 A", Some(0.08), Some(0.002)).status,
        Status::Fail
    );
    // No reference: reported. No atom: unevaluated.
    assert_eq!(
        drift_row("0.25 to 0.15 A", Some(1.0), None).status,
        Status::Reported
    );
    assert_eq!(
        drift_row("0.25 to 0.15 A", None, Some(0.1)).status,
        Status::Unevaluated
    );
}
