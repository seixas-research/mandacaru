//! The `hubbard_u` option as Rust reads it: the typed request, its units, its form field and
//! every refusal (each names `hubbard_u`, and the element when there is one).
use mandacaru_core::models::hubbard::{shell_l, shell_letter, Form};
use mandacaru_core::models::hubbard_request::{
    check_crystal_case, check_scope, CrystalCase, Request, Use,
};
use mandacaru_core::units::HARTREE_TO_EV;
use mandacaru_core::Error;

fn message(text: &str) -> String {
    match Request::parse(text) {
        Err(Error::Invalid(m)) => m,
        other => panic!("{text}: expected an Invalid refusal, got {other:?}"),
    }
}

#[test]
fn a_mapping_resolves_into_typed_entries_in_hartree() {
    let request = Request::parse(r#"{"Ni": {"l": "d", "U": 6.0, "J": 0.5}}"#).unwrap();
    let ni = request.entry("Ni").unwrap();
    assert_eq!((ni.l, ni.letter(), ni.form), (2, 'd', Form::Dudarev));
    // Exact: the conversion is one division, the same one the Python constant is used in.
    assert_eq!(ni.u, 6.0 / HARTREE_TO_EV);
    assert_eq!(ni.j, 0.5 / HARTREE_TO_EV);
    assert_eq!(ni.u_eff(), 6.0 / HARTREE_TO_EV - 0.5 / HARTREE_TO_EV);
    assert_eq!(request.form(), Form::Dudarev);
}

#[test]
fn j_defaults_to_zero_integers_are_numbers_and_entries_follow_the_symbols() {
    let request =
        Request::parse(r#"{"Gd": {"l": "f", "U": 6}, "Cu": {"l": "d", "U": 4}}"#).unwrap();
    let symbols: Vec<_> = request.entries.iter().map(|e| e.symbol.as_str()).collect();
    assert_eq!(symbols, ["Cu", "Gd"]);
    let gd = request.entry("Gd").unwrap();
    assert_eq!((gd.l, gd.letter(), gd.j), (3, 'f', 0.));
    assert_eq!(gd.u, 6.0 / HARTREE_TO_EV);
    assert!(request.entry("Ni").is_none());
}

#[test]
fn the_form_field_is_optional_and_names_a_form_the_engine_implements() {
    for form in Form::ALL {
        let text = format!(
            r#"{{"Ni": {{"l": "d", "U": 3.0, "form": "{}"}}}}"#,
            form.name()
        );
        assert_eq!(Request::parse(&text).unwrap().form(), form);
        assert_eq!(Form::parse(form.name()).unwrap(), form);
    }
    let omitted = Request::parse(r#"{"Ni": {"l": "d", "U": 3.0}}"#).unwrap();
    let explicit = Request::parse(r#"{"Ni": {"l": "d", "U": 3.0, "form": "dudarev"}}"#).unwrap();
    assert_eq!(omitted, explicit);
    let unknown = message(r#"{"Ni": {"l": "d", "U": 3.0, "form": "amf"}}"#);
    for part in ["hubbard_u", "Ni", "amf", "dudarev", "liechtenstein"] {
        assert!(unknown.contains(part), "{unknown}");
    }
    assert!(message(r#"{"Ni": {"l": "d", "U": 3.0, "form": 1}}"#).contains("form must be a string"));
}

#[test]
fn slater_ratios_parse_for_liechtenstein_and_refuse_invalid_combinations() {
    use mandacaru_core::models::hubbard_slater::Ratios;
    let d_custom = Request::parse(
        r#"{"Ni": {"l": "d", "U": 5.0, "J": 0.9, "form": "liechtenstein", "f4_f2": 0.7}}"#,
    )
    .unwrap();
    assert_eq!(
        d_custom.entry("Ni").unwrap().ratios,
        Ratios::new(2, Some(0.7), None).unwrap()
    );
    let f_custom = Request::parse(
        r#"{"Gd": {"l": "f", "U": 6.0, "J": 0.7, "form": "liechtenstein", "f4_f2": 0.65, "f6_f2": 0.48}}"#,
    )
    .unwrap();
    assert_eq!(
        f_custom.entry("Gd").unwrap().ratios,
        Ratios::new(3, Some(0.65), Some(0.48)).unwrap()
    );
    assert!(message(r#"{"Ni": {"l": "d", "U": 5.0, "f4_f2": 0.7}}"#).contains("liechtenstein"));
    assert!(
        message(r#"{"Ni": {"l": "d", "U": 5.0, "form": "liechtenstein", "f6_f2": 0.5}}"#)
            .contains("f6_f2")
    );
    assert!(
        message(r#"{"Ni": {"l": "d", "U": 5.0, "form": "liechtenstein", "f4_f2": 1.2}}"#)
            .contains("f4_f2")
    );
    assert!(
        message(r#"{"Ni": {"l": "d", "U": 5.0, "form": "liechtenstein", "f4_f2": NaN}}"#)
            .contains("finite number")
    );
}

#[test]
fn the_shell_letters_are_d_and_f() {
    assert_eq!((shell_l("d"), shell_l("f")), (Some(2), Some(3)));
    for letter in ["p", "s", "", "dd", "D"] {
        assert_eq!(shell_l(letter), None, "{letter:?}");
    }
    assert_eq!(
        (shell_letter(2), shell_letter(3), shell_letter(1)),
        (Some('d'), Some('f'), None)
    );
}

#[test]
fn every_malformed_option_is_refused_with_its_reason() {
    let cases: [(&str, &[&str]); 29] = [
        ("{}", &["must map an element symbol"]),
        ("[]", &["must map an element symbol"]),
        (r#""Ni""#, &["must map an element symbol", "'Ni'"]),
        ("3", &["must map an element symbol"]),
        ("null", &["must map an element symbol"]),
        ("{", &["not valid JSON"]),
        (
            r#"{"Xx": {"l": "d", "U": 1.0}}"#,
            &["'Xx' is not an element symbol"],
        ),
        (
            r#"{"X": {"l": "d", "U": 1.0}}"#,
            &["'X' is not an element symbol"],
        ),
        (
            r#"{"ni": {"l": "d", "U": 1.0}}"#,
            &["'ni' is not an element symbol"],
        ),
        (
            r#"{"NaN": {"l": "d", "U": 1.0}}"#,
            &["'NaN' is not an element symbol"],
        ),
        (r#"{"Ni": 6.0}"#, &["'Ni'", "needs the keys"]),
        (r#"{"Ni": {"U": 6.0}}"#, &["'Ni'", "needs the keys"]),
        (r#"{"Ni": {"l": "d"}}"#, &["'Ni'", "needs the keys"]),
        (
            r#"{"Ni": {"l": "d", "U": 6.0, "K": 1.0}}"#,
            &["'Ni'", "needs the keys"],
        ),
        (r#"{"Ni": {"l": "p", "U": 6.0}}"#, &["'Ni'", "'d' or 'f'"]),
        (r#"{"Ni": {"l": 2, "U": 6.0}}"#, &["'Ni'", "'d' or 'f'"]),
        (
            r#"{"Ni": {"l": "d", "U": -1.0}}"#,
            &["'Ni'", "U must be a finite number >= 0 in eV"],
        ),
        (
            r#"{"Ni": {"l": "d", "U": true}}"#,
            &["'Ni'", "U must be a finite number >= 0", "true"],
        ),
        (
            r#"{"Ni": {"l": "d", "U": "6"}}"#,
            &["U must be a finite number >= 0", "\"6\""],
        ),
        (
            r#"{"Ni": {"l": "d", "U": null}}"#,
            &["U must be a finite number >= 0"],
        ),
        (
            r#"{"Ni": {"l": "d", "U": NaN}}"#,
            &["'Ni'", "U must be a finite number >= 0", "NaN"],
        ),
        (
            r#"{"Ni": {"l": "d", "U": Infinity}}"#,
            &["U must be a finite number >= 0", "Infinity"],
        ),
        (
            r#"{"Ni": {"l": "d", "U": -Infinity}}"#,
            &["U must be a finite number >= 0"],
        ),
        (
            r#"{"Ni": {"l": "d", "U": 1.0, "J": -0.1}}"#,
            &["'Ni'", "J must be a finite number >= 0"],
        ),
        (
            r#"{"Ni": {"l": "d", "U": 1.0, "J": NaN}}"#,
            &["J must be a finite number >= 0"],
        ),
        (
            r#"{"Ni": {"l": "d", "U": 1.0, "J": false}}"#,
            &["J must be a finite number >= 0"],
        ),
        (
            r#"{"Ni": {"l": "d", "U": 1.0, "J": 2.0}}"#,
            &["'Ni'", "J = 2 eV exceeds U = 1 eV"],
        ),
        (r#"{"Ni": {"l": "d", "U": 1e999}}"#, &["not valid JSON"]),
        (
            r#"{"Ni": {"l": "d", "U": 1.0, "form": "x"}}"#,
            &["'Ni'", "unknown Hubbard form"],
        ),
    ];
    for (text, parts) in cases {
        let m = message(text);
        assert!(m.contains("hubbard_u"), "{text}: {m}");
        for part in parts {
            assert!(m.contains(part), "{text}: {m:?} lacks {part:?}");
        }
    }
}

#[test]
fn the_non_finite_tokens_inside_strings_are_left_alone() {
    // A string that spells a token is a string, not a number: the value is refused as one, and
    // the quoted text comes back unchanged in the message.
    let m = message(r#"{"Ni": {"l": "d", "U": "NaN -Infinity"}}"#);
    assert!(m.contains(r#""NaN -Infinity""#), "{m}");
    // An escaped quote does not end the string early.
    let m = message(r#"{"Ni": {"l": "d", "U": "a\"NaN"}}"#);
    assert!(m.contains(r#"a\"NaN"#), "{m}");
}

/// The uses whose hybrid arm is lifted: the molecule SCF and force, the crystal SCF, force and
/// stress, and the crystal post-processing frames. An arm flips in the change whose gates pass.
const LIFTED: [Use; 6] = [
    Use::MolecularScf,
    Use::MolecularForce,
    Use::CrystalScf,
    Use::CrystalForce,
    Use::CrystalStress,
    Use::Postprocess,
];

#[test]
fn every_use_takes_a_semilocal_functional_and_only_the_lifted_ones_a_hybrid() {
    for scope in Use::ALL {
        for xc in ["lda", "pbe", "r2scan", "pbe+rvv10", "r2scan+rvv10"] {
            check_scope(xc, "float64", scope).unwrap();
        }
        match check_scope("hse06", "float64", scope) {
            Ok(()) => assert!(LIFTED.contains(&scope), "{scope:?} takes a hybrid unlifted"),
            Err(Error::Unsupported(m)) => {
                assert!(
                    !LIFTED.contains(&scope),
                    "{scope:?} refuses a lifted hybrid: {m}"
                );
                assert!(
                    m.contains("hubbard_u")
                        && m.contains("hybrid functional 'hse06'")
                        && m.contains(scope.name()),
                    "{m}"
                );
            }
            other => panic!("{scope:?}: {other:?}"),
        }
    }
}

#[test]
fn every_use_names_itself_and_no_two_share_a_name() {
    let mut names: Vec<_> = Use::ALL.iter().map(|scope| scope.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), Use::ALL.len());
}

#[test]
fn the_precision_branch_is_the_same_for_every_use() {
    for scope in Use::ALL {
        match check_scope("lda", "float32", scope) {
            Err(Error::Invalid(m)) => {
                assert!(m.contains("hubbard_u needs precision='float64'"), "{m}")
            }
            other => panic!("{scope:?}: {other:?}"),
        }
        // A hybrid the use refuses is refused as a hybrid first; a lifted one reaches the
        // precision.
        let expected_hybrid = !LIFTED.contains(&scope);
        assert_eq!(
            matches!(
                check_scope("hse06", "float32", scope),
                Err(Error::Unsupported(_))
            ),
            expected_hybrid,
            "{scope:?}"
        );
    }
}

#[test]
fn the_request_checks_the_scope_of_a_crystal_and_takes_a_hybrid_there() {
    let request = Request::parse(r#"{"Ni": {"l": "d", "U": 3.0}}"#).unwrap();
    for xc in ["lda", "pbe", "r2scan", "pbe+rvv10", "r2scan+rvv10", "hse06"] {
        request.require_scope(xc, "float64").unwrap();
    }
    for xc in ["lda", "hse06"] {
        match request.require_scope(xc, "float32") {
            Err(Error::Invalid(m)) => {
                assert!(m.contains("hubbard_u needs precision='float64'"), "{m}")
            }
            other => panic!("{xc}: {other:?}"),
        }
    }
}

fn case(spinor: bool, spins: usize, reduced_mesh: bool) -> CrystalCase {
    CrystalCase {
        spinor,
        spins,
        reduced_mesh,
    }
}

#[test]
fn a_hybrid_crystal_is_gated_for_one_unpolarized_block_on_the_whole_or_halved_mesh() {
    // The cases the hybrid arms of the crystal SCF, force and stress take: one block, the mesh as
    // listed.
    check_crystal_case("hse06", case(false, 1, false)).unwrap();
    // Each case it leaves out is refused by name, with the cause.
    for (what, cause) in [
        (case(true, 1, false), Use::Spinor.name()),
        (case(false, 2, false), "two spin channels"),
        (case(false, 1, true), "beyond time reversal"),
    ] {
        match check_crystal_case("hse06", what) {
            Err(Error::Unsupported(m)) => assert!(
                m.contains("hubbard_u")
                    && m.contains("hybrid functional 'hse06'")
                    && m.contains(cause),
                "{what:?}: {m}"
            ),
            other => panic!("{what:?}: {other:?}"),
        }
    }
    // A spinor takes the spinor arm of the table first, whatever else it is.
    match check_crystal_case("hse06", case(true, 2, true)) {
        Err(Error::Unsupported(m)) => assert!(m.contains(Use::Spinor.name()), "{m}"),
        other => panic!("{other:?}"),
    }
    // A semilocal functional has no such case: every crystal the options allow is in scope.
    for xc in ["lda", "pbe", "r2scan", "pbe+rvv10", "r2scan+rvv10"] {
        for what in [case(true, 1, true), case(false, 2, true)] {
            check_crystal_case(xc, what).unwrap();
        }
    }
}

#[test]
fn an_unknown_form_lists_the_implemented_ones() {
    let Err(Error::Invalid(m)) = Form::parse("around-mean-field") else {
        panic!("must raise")
    };
    for form in Form::ALL {
        assert!(m.contains(form.name()), "{m}");
    }
}
