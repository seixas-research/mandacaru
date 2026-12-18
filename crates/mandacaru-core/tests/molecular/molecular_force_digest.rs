//! The float64 forces of the molecular routes as the bit patterns of their sums: the variational
//! force of a Hartree-Fock water, the device force of a dense and of a truncated
//! double-factorized model (the pair-side contraction of `cholesky_force.rs`) and the
//! Kohn-Sham force of a PAW molecule. The generic scalar of the force integrals must leave a
//! float64 force exactly as it was: the digests were recorded on the tree before it.
use crate::paw_forces_support;

use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{
    double_factorized::Representation, forces::Gradient, MolecularIntegrals, ScfOptions,
};
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::{properties, response, response::MeasuredDensities, SolveOptions};
use paw_forces_support::synthetic::{integrals, integrals_with, options, solve, Method, H2};

/// A hash of the bit pattern of every value in order (a sum of a force that is zero by symmetry
/// would pin rounding noise only).
fn bits(values: &[f64]) -> String {
    let hash = values.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
        (h ^ v.to_bits())
            .wrapping_mul(0x0000_0100_0000_01b3)
            .rotate_left(7)
    });
    format!("{hash:016x}")
}

#[test]
fn the_float64_hartree_fock_force_of_water_has_its_recorded_digest() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let found = {
        let geometry = Geometry::new(
            vec![8, 1, 1],
            vec![[4., 4., 4.], [4.757, 4., 4.586], [3.243, 4., 4.586]],
            [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let grid =
            SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
        let integrals = MolecularIntegrals::new(
            &ctx,
            geometry,
            grid,
            r#"{"name":"HAO"}"#,
            "spectral",
            None,
            Precision::Float64,
        )
        .unwrap();
        let state = integrals
            .mean_field("rhf", [5, 5], &ScfOptions::default())
            .unwrap();
        let gradient = integrals.gradient(&state).unwrap();
        bits(gradient.total.as_slice())
    };
    println!("DIGEST water HF force {found}");
    assert_eq!(found, "dbd20496d7bc7196");
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_float64_device_forces_of_a_dense_and_a_truncated_model_have_their_digests() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = integrals(&ctx, &H2, "lda");
    let reference = solve(&base, Method::Hf("rhf"), [1, 1]);
    let spec = r#"{"orbitals": 4, "method": "mp2"}"#;
    let dense = reference.active_model(&base, spec).unwrap();
    let truncated = reference
        .active_model_with(
            &base,
            spec,
            Representation::DoubleFactorized { truncation: 1e-4 },
        )
        .unwrap();
    let problem = dense
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let mut found = String::new();
    for (name, model) in [("dense", &dense), ("truncated", &truncated)] {
        let problem = model
            .problem(&base.context, "jordan_wigner", true, false, true)
            .unwrap();
        let prepared = problem
            .prepare_state(&solved.indices, &solved.parameters, true)
            .unwrap();
        let basis = problem.register("force digest").unwrap();
        let rdms =
            properties::spatial_rdms(&ctx, &problem.encoding, basis, prepared.as_slice()).unwrap();
        let one: Vec<f64> = rdms.one.as_slice().iter().map(|v| v.re).collect();
        let two: Vec<f64> = rdms.two.as_slice().iter().map(|v| v.re).collect();
        let measured = MeasuredDensities {
            one: &one,
            two: &two,
            one_error: None,
            two_error: None,
        };
        let force =
            response::device_gradient(&base, &reference, model, &measured, None, false).unwrap();
        found.push_str(&format!("{name} {} ", bits(force.gradient.as_slice())));
    }
    println!("DIGEST device force {found}");
    assert_eq!(
        found.trim(),
        "dense f134bcaba232b196 truncated 02b3c56641c5255d"
    );
    drop((dense, truncated, problem, solved, reference, base));
    assert_eq!(ctx.memory_used(), 0);
}

/// One digest for a whole PAW force: the hash of every term's name and bit pattern (the total
/// first), so a flip names its term in the failure message.
fn paw_force_digest(label: &str, gradient: &Gradient) -> (String, String) {
    let mut parts = vec![format!("total {}", bits(gradient.total.as_slice()))];
    for (name, values) in &gradient.terms {
        parts.push(format!("{name} {}", bits(values.as_slice())));
    }
    let breakdown = parts.join("\nDIGEST   ");
    let all = parts.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, part| {
        part.bytes().fold(h, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    });
    println!("DIGEST {label} {all:016x}\nDIGEST   {breakdown}");
    (format!("{all:016x}"), breakdown)
}

/// The digests of the cases of one test, printed all before any is compared (so a recording run
/// shows every case) and then asserted together.
#[derive(Default)]
struct Digests(Vec<(String, String, String, String)>);

impl Digests {
    fn add(&mut self, label: &str, gradient: &Gradient, expected: &str) {
        let (found, breakdown) = paw_force_digest(label, gradient);
        self.0
            .push((label.into(), found, expected.into(), breakdown));
    }

    fn assert(self) {
        for (label, found, expected, breakdown) in self.0 {
            assert_eq!(found, expected, "{label}\n    {breakdown}");
        }
    }
}

/// The Kohn-Sham digests of the PAW states moved on 2026-12-18, when the spheres' one-center Hartree
/// and (for the semilocal functionals) exchange-correlation became exact: the Hartree-Fock digests
/// (which carry the pair tensor whole) did not move, and the identity that fixes the new ones is
/// that the force is the derivative of the energy (`molecular_sphere_terms`, the variational-force
/// tests of `molecular_ks_variational_force`). The old and new values are in `STATUS_LOG.md`: they
/// moved a second time the same day, when a cold SCF began to take the exact terms late (the same
/// fixed point by another path, forces equal to the SCF's convergence: the bits of the last digits).
/// Off the bond axis, so every direction carries a force.
const H2_TILTED: [[f64; 3]; 2] = [[0.05, -0.03, -0.8], [0.02, 0.04, 0.8]];

#[test]
fn the_float64_paw_forces_of_closed_and_open_shell_states_have_their_digests() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let mut digests = Digests::default();
    for (label, functional, method, particles, expected) in [
        (
            "lda rhf",
            "lda",
            Method::Hf("rhf"),
            [1, 1],
            "9ccfc2dab16866eb",
        ),
        (
            "pbe ks",
            "pbe",
            Method::Ks("pbe"),
            [1, 1],
            "ea0c78af220950ba",
        ),
        (
            "lda uhf",
            "lda",
            Method::Hf("uhf"),
            [2, 1],
            "8fe877a8ec632ca9",
        ),
        (
            "pbe uks",
            "pbe",
            Method::Ks("pbe"),
            [2, 1],
            "a20c55e1e39beed0",
        ),
        // The dataset is the PBE one, as for every meta-GGA and screened-hybrid reference.
        (
            "r2scan ks",
            "pbe",
            Method::Ks("r2scan"),
            [1, 1],
            "c548d21120c73499",
        ),
    ] {
        let base = integrals(&ctx, &H2_TILTED, functional);
        let state = solve(&base, method, particles);
        digests.add(label, &base.gradient(&state).unwrap(), expected);
    }
    assert_eq!(ctx.memory_used(), 0);
    digests.assert();
}

#[test]
fn the_float64_paw_force_of_a_dft_plus_u_state_has_its_digest() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let request = r#"{"H": {"l": "d", "U": 400.0, "J": 0.0, "form": "dudarev"}}"#;
    let mut digests = Digests::default();
    for (label, particles, expected) in [
        ("pbe+u rks", [1, 1], "c5108af62863954b"),
        ("pbe+u uks", [2, 1], "fdd33486730421ce"),
    ] {
        let base = integrals_with(
            &ctx,
            &H2_TILTED,
            "pbe",
            Precision::Float64,
            2,
            Some(request),
        );
        let state = solve(&base, Method::Ks("pbe"), particles);
        digests.add(label, &base.gradient(&state).unwrap(), expected);
    }
    assert_eq!(ctx.memory_used(), 0);
    digests.assert();
}

#[test]
fn the_float64_paw_forces_of_spinor_states_have_their_digests() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let base = integrals(&ctx, &H2_TILTED, "lda");
    let mut digests = Digests::default();
    let ghf = base.mean_field("ghf", [2, 1], &options()).unwrap();
    assert!(ghf.converged);
    digests.add("lda ghf", &base.gradient(&ghf).unwrap(), "b6c1b8efc1475fce");
    let ks = base
        .spinor_kohn_sham("lda", 2, &Default::default())
        .unwrap();
    assert!(ks.converged);
    digests.add(
        "lda spinor ks",
        &base.gradient(&ks).unwrap(),
        "486b995435a98fb5",
    );
    drop((ghf, ks, base));
    assert_eq!(ctx.memory_used(), 0);
    digests.assert();
}

/// The dataset is the PBE one, as for every screened-hybrid reference. The digest moved from
/// `e0d47b619d311507` when the spheres gained the all-electron side of the grid's
/// `hole(0) - PBE_x` replacement (`screened_atom::screened_hybrid`, 2026-12-16): a new term in the
/// energy, with the finite-difference force checks of the same engine unchanged; and from
/// `4224a19e26017fd1` when the spheres' one-center Hartree became exact (the quadratic remainder
/// beyond the datasets' first order; the hybrid's exchange-correlation stays linear).
#[test]
fn the_float64_paw_force_of_a_hse06_state_has_its_digest() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = integrals(&ctx, &H2_TILTED, "pbe");
    let state = solve(&base, Method::Ks("hse06"), [1, 1]);
    let mut digests = Digests::default();
    digests.add(
        "hse06 ks",
        &base.gradient(&state).unwrap(),
        "8f0ce6d8c9162f3b",
    );
    drop((state, base));
    assert_eq!(ctx.memory_used(), 0);
    digests.assert();
}
