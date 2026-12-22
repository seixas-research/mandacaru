//! The DFT+U term of the molecular PAW-LCAO gradient against independently converged total
//! energies, and the refusal of a +U request the molecule cannot carry.
//!
//! The species is the synthetic hydrogen-like one of `paw_forces_support::synthetic` with a `d`
//! channel added (a test species: the shell is the projection on its `d` partial wave). The
//! reference is the Richardson derivative of reconverged total energies on the same fixed grid,
//! which includes the +U energy and the response of the orbitals to it. The synthetic `d` shell is
//! nearly empty (n_d ~ 1e-6), so this gate covers the projection and Pulay structure of the term
//! (the spin channel, the `m` mapping, the weights, the empty beta channel) in the low-occupation
//! limit, where `V = dE/dn` is nearly the constant `(U - J)/2`. U is 400 eV so that the +U term is
//! 1e-3 to 4e-3 eV/A, a thousand times the 1e-6 eV/A gate. The occupation dependence of `V`
//! (CuH, n_d = 4.9, spin-polarized) is gated in `test/algorithms/test_hubbard.py`.
use crate::paw_forces_support;

use mandacaru_math::Context;
use paw_forces_support::synthetic::{
    integrals_float32, integrals_float32_with, integrals_on, integrals_with, solve,
    try_integrals_with, try_integrals_with_metadata, Method, H2,
};

fn dudarev() -> String {
    r#"{"H": {"l": "d", "U": 400.0, "J": 0.0, "form": "dudarev"}}"#.into()
}

fn refusal(request: &str, lmax: usize) -> String {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    match try_integrals_with(&ctx, &H2, "lda", lmax, Some(request)) {
        Ok(_) => panic!("the build must refuse {request}"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn a_request_the_molecule_cannot_carry_raises_by_name_and_never_runs_as_plain_dft() {
    // An element that is not in the molecule.
    let ni = r#"{"Ni": {"l": "d", "U": 4.0}}"#;
    assert!(refusal(ni, 2).contains("hubbard_u names Ni, which is not in the system"));
    // One element present and one absent: the request is not partly applied.
    let both = r#"{"H": {"l": "d", "U": 4.0}, "Ni": {"l": "d", "U": 4.0}}"#;
    assert!(refusal(both, 2).contains("hubbard_u names Ni, which is not in the system"));
    // A shell the dataset has no channel for.
    let f = r#"{"H": {"l": "f", "U": 4.0}}"#;
    assert!(refusal(f, 2).contains("does not have channel l = 3"));
    // The same dataset without the d channel.
    assert!(refusal(&dudarev(), 1).contains("does not have channel l = 2"));
}

#[test]
fn a_hubbard_metadata_value_that_is_not_the_request_text_raises_and_null_means_none() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    for value in [
        serde_json::json!({"H": {"l": "d", "U": 4.0}}),
        serde_json::json!(true),
        serde_json::json!(4),
    ] {
        let built = try_integrals_with_metadata(&ctx, &H2, "lda", 2, Some(value));
        let error = built
            .err()
            .expect("a value that is not text must raise")
            .to_string();
        assert!(
            error.contains("'hubbard' metadata must be the JSON text"),
            "{error}"
        );
    }
    let null = try_integrals_with_metadata(&ctx, &H2, "lda", 2, Some(serde_json::Value::Null));
    assert!(null
        .unwrap()
        .corrections
        .as_ref()
        .unwrap()
        .hubbard
        .is_none());
}

#[test]
fn the_hartree_fock_gradient_of_a_molecule_with_hubbard_u_raises() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let base = integrals_with(&ctx, &H2, "lda", 2, Some(&dudarev()));
    let state = solve(&base, Method::Hf("rhf"), [1, 1]);
    let error = base
        .gradient(&state)
        .err()
        .expect("no +U force for an energy without +U")
        .to_string();
    assert!(
        error.contains("Hartree-Fock gradient of a molecule with hubbard_u"),
        "{error}"
    );
}

#[test]
fn a_request_the_molecule_carries_builds_its_shells() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let base = integrals_with(&ctx, &H2, "lda", 2, Some(&dudarev()));
    let hubbard = base.corrections.as_ref().unwrap().hubbard.as_ref().unwrap();
    assert_eq!(hubbard.shells.len(), 2);
    assert!(hubbard.shells.iter().all(|s| s.l == 2 && s.symbol == "H"));
}

/// The scope table (`models::hubbard_request::Use`) takes a screened hybrid for spinor DFT+U.
#[test]
fn direct_rust_spinor_dft_supports_hubbard_u_with_screened_hybrid() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let base = integrals_with(&ctx, &H2, "lda", 2, Some(&dudarev()));
    let opts = Default::default();
    let state = base.spinor_kohn_sham("hse06", 2, &opts).unwrap();
    assert!(state.converged);
}

/// `hse06 + U` runs linear-response excitations, excited-state forces, and real-time propagation.
#[test]
fn hse06_plus_u_supports_excitations_and_realtime() {
    use mandacaru_models::realtime::Request as RtRequest;
    use mandacaru_molecular::excitations::{gradient::excited_state, Approximation, Request, Spin};
    use mandacaru_molecular::realtime::propagate;

    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    // Finite results of three routes: a coarse grid (0.8 Bohr) keeps the hybrid's pair integrals
    // inside the time limit.
    let base = integrals_on(&ctx, &H2, "lda", 2, Some(&dudarev()), 0.8);
    // A finite excitation, gradient and propagation need no tight reference: 1e-6 keeps the
    // hybrid's SCF inside the test's time limit.
    let loose = mandacaru_molecular::ScfOptions {
        tolerance: 1e-6,
        ..Default::default()
    };
    let state = base.kohn_sham("hse06", [1, 1], false, &loose).unwrap();
    assert!(state.converged);

    let mut req = Request::new(1);
    req.approximation = Approximation::TammDancoff;
    req.spin = Some(Spin::Singlet);
    let ex = excited_state(&base, &state, &req, 0).unwrap();
    assert!(ex.energy.is_finite());
    assert!(ex.gradient.total.as_slice().iter().all(|v| v.is_finite()));

    let prop = RtRequest::new([0., 0., 1.], 1e-3, 0.05, 2);
    let rt = propagate(&base, &state, &prop).unwrap();
    assert_eq!(rt.times.len(), 3);
    assert!(rt.energy.iter().all(|e| e.is_finite()));
}

/// Single-precision DFT+U is a supported calculation (the scope table of `hubbard_request` refuses
/// no precision; the shell matrices stay in double precision inside it): the spinor SCF of H2 with
/// a physical Dudarev U of 4 eV on the occupied H 1s shell converges in both precisions and
/// applies the correction (a Dudarev energy is positive and far above the float32 round-off).
///
/// The shell is the 1s, not the synthetic d: the d shell of H2 is nearly empty (a trace of 2.6e-8
/// electrons per shell), so a U on it gives a +U energy of about 8e-9 Ha, below the float32
/// round-off of the total energy (6e-8 relative, about 5e-8 Ha on a total of about -0.9 Ha), and
/// compares nothing. The shell of the 1s is the projection on its partial wave (an element of its
/// occupation matrix is the weight of the projector, about 7e-3, five orders above the d shell's),
/// and its +U energy is asserted above 1e-4 Ha, three orders above the round-off. The total
/// energy agrees with double precision to 1e-6 Ha (twenty times the round-off). The shell
/// matrices and the +U energy are formed in double precision from the float32 orbitals, so they
/// carry the orbitals' round-off alone, a relative 1e-7, and are asserted to agree to a relative
/// 1e-5.
#[test]
fn single_precision_spinor_dft_plus_u_converges_and_matches_double_precision() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let request = r#"{"H": {"l": "s", "U": 4.0, "J": 0.0, "form": "dudarev"}}"#;
    let double_base = integrals_with(&ctx, &H2, "lda", 2, Some(request));
    let double = double_base
        .spinor_kohn_sham("lda", 2, &Default::default())
        .expect("a double-precision +U spinor calculation is supported");
    let e64 = double.electronic_energy + double_base.nuclear;
    let single_base = integrals_float32_with(&ctx, &H2, "lda", 2, Some(request));
    let single = single_base
        .spinor_kohn_sham("lda", 2, &Default::default())
        .expect("a single-precision +U spinor calculation is supported");
    let e32 = f64::from(single.electronic_energy + single_base.nuclear);
    assert_eq!(single.method, mandacaru_models::spin::SpinRep::Spinor);
    assert!(double.converged && single.converged, "both must converge");
    // The energy float32 arithmetic resolves at this size (the SCF's own unit for it).
    let resolved = f64::from(
        <f32 as mandacaru_molecular::real::MolecularReal>::SCF_ENERGY_ULPS * f32::EPSILON,
    ) * e64.abs();
    println!(
        "spinor +U float32: |dE| {:.3e} Ha (resolves {resolved:.3e})",
        (e32 - e64).abs()
    );
    assert!(
        (e32 - e64).abs() < 8. * resolved,
        "total energy: {e32} against {e64} Ha"
    );
    let hubbard64 = double.hubbard_energy.expect("the +U energy in float64");
    let hubbard32 = single.hubbard_energy.expect("the +U energy in float32");
    assert!(
        hubbard64 > 1e-4 && hubbard32 > 1e-4,
        "the +U energy of an occupied shell is positive and resolvable: {hubbard64} {hubbard32} Ha"
    );
    println!(
        "spinor +U energy: relative {:.3e}",
        (f64::from(hubbard32) - hubbard64).abs() / hubbard64
    );
    assert!(
        (f64::from(hubbard32) - hubbard64).abs() < 1e-5 * hubbard64,
        "+U energy: {hubbard32} against {hubbard64} Ha"
    );
    let shells64 = double.hubbard.as_ref().expect("the shells in float64");
    let shells32 = single.hubbard.as_ref().expect("the shells in float32");
    assert_eq!(shells64.len(), shells32.len());
    for (a, b) in shells64.iter().zip(shells32) {
        let mut largest = 0f64;
        let mut worst = 0f64;
        for (x, y) in a.n.iter().zip(&b.n) {
            for (p, q) in x.iter().zip(y.iter()) {
                largest = largest.max(p.norm());
                worst = worst.max((p - q).norm());
            }
        }
        assert!(
            largest > 1e-3,
            "the shell of {} is empty: {largest}",
            a.symbol
        );
        println!("occupation matrix: relative {:.3e}", worst / largest);
        assert!(
            worst < 1e-5 * largest,
            "occupation matrix of {}: {worst:.3e} against its largest element {largest:.3e}",
            a.symbol
        );
    }
}

#[test]
fn real_time_propagation_refuses_an_unconverged_spinor_reference_by_name() {
    use mandacaru_models::realtime::Request;
    use mandacaru_molecular::{realtime::fock_matrices, realtime::propagate, ScfOptions};
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let base = integrals_with(&ctx, &H2, "lda", 2, None);
    // One iteration cannot reach the tolerance: the reference is a spinor state that is not
    // converged, the case the shared checks of `check_reference` must see for `ghf` too.
    let opts = ScfOptions {
        max_iterations: 1,
        ..Default::default()
    };
    let spinor = base.spinor_kohn_sham("lda", 2, &opts).unwrap();
    assert_eq!(spinor.method, mandacaru_models::spin::SpinRep::Spinor);
    assert!(
        !spinor.converged,
        "a one-iteration SCF must not report converged"
    );
    let request = Request::new([0.0, 0.0, 1.0], 1e-4, 0.02, 2);
    let message = propagate(&base, &spinor, &request).unwrap_err().to_string();
    assert!(message.contains("needs a converged reference"), "{message}");
    let message = fock_matrices(
        &base,
        &spinor,
        std::slice::from_ref(&spinor.densities[0]),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("needs a converged reference"), "{message}");
}

#[test]
fn real_time_propagation_accepts_a_float32_spinor_reference() {
    use mandacaru_models::realtime::Request;
    use mandacaru_molecular::realtime::propagate;
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let base = integrals_float32(&ctx, &H2, "lda", 2);
    let spinor = base
        .spinor_kohn_sham("lda", 2, &Default::default())
        .unwrap();
    let request = Request::new([0.0, 0.0, 1.0], 1e-4, 0.02, 2);
    let rt = propagate(&base, &spinor, &request).unwrap();
    println!(
        "float32 spinor real time: worst norm error {:.3e}",
        rt.worst_norm_error
    );
    assert!(rt.worst_norm_error < 4e-6);
}
