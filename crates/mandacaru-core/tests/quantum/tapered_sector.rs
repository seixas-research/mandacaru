//! The tapered sector. After `taper()` a problem built on the particle-number sector
//! keeps a sector: the image of the number sector's determinants in the reference's Z2 sector,
//! `Taper::bits` of each, not the whole `2^(n-k)` register.
//!
//! * `Taper::expand_bits` and `Taper::lift_phase` are pinned against `Taper::lift` (the Cliffords
//!   applied to a whole tapered state) before anything else in this file is trusted: the lift of a
//!   tapered ket `c` is `lift_phase(b) |b>` with `b = expand_bits(c)`.
//! * The sizes: the C2v water model (whose classes are known) tapers to 65 determinants on an
//!   8-qubit register (256 kets), H2 to 2.
//! * At equal generators and parameters the tapered sector's energy and gradient are the number
//!   sector's, and its density matrices (lifted through the signed map), `S^2` and transition
//!   densities are the untapered ones.
//! * The whole tapered register (`sector=False`) and the Hamiltonian-variational ansatz on a
//!   tapered register give the untapered numbers.
//!
//! The forces of a tapered register are pinned in `molecular/double_factorized_routes.rs`.
use super::sector::{c2v, molecule, WATER};
use mandacaru_algebra::{Encoding, Operator};
use mandacaru_math::{storage::Precision, Context, C64};
use mandacaru_quantum::{
    hva::HvaOptions,
    model::{Measurement, ModelProblem, ProblemOptions},
    optimizer::{Method, Options},
    tapering::Taper,
    QuantumProblem, SolveOptions,
};

pub(crate) fn options(sector: bool, taper: bool) -> ProblemOptions {
    ProblemOptions {
        mapping: "jordan_wigner".into(),
        sector,
        symmetry_sector: false,
        dense: false,
        include_singles: true,
        sparse: false,
        pool: "fermionic".into(),
        precision: Precision::Float64,
        taper,
        register_free: false,
        measurement: Measurement::Qwc,
        bloch_momentum: None,
        whole_pool: None,
    }
}

fn difference(a: &[C64], b: &[C64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0., f64::max)
}

/// The largest miss of `lift_phase(b) |b>` against `Taper::lift` of a tapered state, over the
/// unit vectors of `kets` and one dense superposition of the whole tapered register.
fn pin_against_lift(ctx: &Context, case: &str, h: &Operator, encoding: &Encoding, kets: usize) {
    let taper = Taper::find(ctx, h, encoding.reference())
        .unwrap()
        .expect("a Z2 symmetry");
    let size = 1usize << taper.width();
    let mut worst = 0f64;
    let mut check = |state: &[C64]| {
        let lifted = taper.lift(ctx, state).unwrap();
        let mut expected = vec![C64::default(); lifted.as_slice().len()];
        for (c, &amplitude) in state.iter().enumerate() {
            let b = taper.expand_bits(c as u64);
            assert!(
                taper.in_sector(b),
                "{case}: ket {c} expands out of the sector"
            );
            assert_eq!(taper.bits(b), c as u64, "{case}: bits inverts expand_bits");
            expected[b as usize] += amplitude * taper.lift_phase(b);
        }
        worst = worst.max(difference(lifted.as_slice(), &expected));
    };
    let step = (size / kets).max(1);
    for c in (0..size).step_by(step) {
        let mut unit = vec![C64::default(); size];
        unit[c] = C64::new(1., 0.);
        check(&unit);
    }
    let dense: Vec<C64> = (0..size)
        .map(|k| C64::new((0.37 * k as f64 + 0.1).sin(), 0.5 * (0.91 * k as f64).cos()))
        .collect();
    check(&dense);
    println!(
        "{case}: {} -> {} qubits, lift_phase against lift: {worst:.1e}",
        taper.n,
        taper.width()
    );
    assert!(
        worst < 1e-13,
        "{case}: the signed map misses the lift by {worst:e}"
    );
}

#[test]
fn the_signed_map_reproduces_the_lift_on_h2_and_lih() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for name in ["H2", "LiH"] {
        let model = molecule(&ctx, name);
        let h = model.operator(&ctx, "jordan_wigner").unwrap();
        let encoding = Encoding::new("jordan_wigner", 2 * model.m, model.particles).unwrap();
        pin_against_lift(&ctx, name, &h, &encoding, 256);
    }
}

#[test]
fn the_signed_map_reproduces_the_lift_on_water_and_the_c2v_model() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let model = molecule(&ctx, "H2O");
    let h = model.operator(&ctx, "jordan_wigner").unwrap();
    let encoding = Encoding::new("jordan_wigner", 2 * model.m, model.particles).unwrap();
    pin_against_lift(&ctx, "H2O", &h, &encoding, 8);
    let (number, _) = c2v(&ctx, &WATER, [4, 4]);
    pin_against_lift(&ctx, "C2v water", &number.hamiltonian, &number.encoding, 8);
}

#[test]
fn the_tapered_sector_has_the_size_of_the_image_of_the_symmetry_sector() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    // The C2v water model: 225 number-sector determinants, 65 in the Z2 sector of the reference,
    // on a register of 12 - 4 = 8 qubits (256 kets).
    let (number, _) = c2v(&ctx, &WATER, [4, 4]);
    let tapered = number.with_taper().unwrap();
    let taper = tapered.taper.as_ref().unwrap();
    assert_eq!(number.basis.as_ref().unwrap().len(), 225);
    assert_eq!(taper.anchors.len(), 4);
    assert_eq!(1usize << tapered.n_qubits(), 256);
    let basis = tapered.basis.as_ref().unwrap();
    assert_eq!(basis.len(), 65);
    assert!(!basis.is_register());
    assert_eq!(
        basis.indices.as_slice()[basis.reference],
        tapered.register_reference()
    );
    // H2: the number sector (4) in the reference's sector is 2 kets of a one-qubit register,
    // by the option route (`taper=True`, `sector` on) as by `with_taper`; the whole register
    // (`sector` off) is the 2 kets of the register.
    let model = molecule(&ctx, "H2");
    let sector = model.problem_with(&ctx, &options(true, true)).unwrap();
    let whole = model.problem_with(&ctx, &options(false, true)).unwrap();
    let plain = model.problem_with(&ctx, &options(true, false)).unwrap();
    assert_eq!(plain.basis.as_ref().unwrap().len(), 4);
    assert_eq!(sector.basis.as_ref().unwrap().len(), 2);
    assert_eq!(1usize << sector.n_qubits(), 2);
    assert!(!sector.basis.as_ref().unwrap().is_register());
    assert!(whole.basis.as_ref().unwrap().is_register());
    assert_eq!(whole.basis.as_ref().unwrap().len(), 1 << whole.n_qubits());
    let by_copy = plain.with_taper().unwrap();
    assert_eq!(
        by_copy.basis.as_ref().unwrap().indices.as_slice(),
        sector.basis.as_ref().unwrap().indices.as_slice()
    );
    // The symmetry sector of a tapered register (`sector="symmetry"` with `taper=True`) is
    // attached to the tapered problem: the same two kets, and the labels of the generators.
    let both = model
        .problem_with(
            &ctx,
            &ProblemOptions {
                symmetry_sector: true,
                ..options(true, true)
            },
        )
        .unwrap();
    assert!(both.taper.is_some());
    assert_eq!(
        both.basis.as_ref().unwrap().indices.as_slice(),
        sector.basis.as_ref().unwrap().indices.as_slice()
    );
    let labels = both.symmetry_sector.as_ref().expect("the Z2 labels");
    assert_eq!(labels.number_dimension, 4);
    assert_eq!(labels.labels.z2(), both.taper.as_ref().unwrap().generators);
    assert_eq!(both.haar_dimension().unwrap(), 2);
    assert_eq!(sector.haar_dimension().unwrap(), 2);
    assert_eq!(whole.haar_dimension().unwrap(), 2);
    assert_eq!(plain.haar_dimension().unwrap(), 4);
}

/// The indices of `plain`'s pool that `tapered` kept, in order.
pub(crate) fn kept_indices(plain: &QuantumProblem, tapered: &QuantumProblem) -> Vec<usize> {
    let dropped: Vec<usize> = tapered.dropped.iter().map(|(i, _)| *i).collect();
    (0..plain.pool.len())
        .filter(|i| !dropped.contains(i))
        .collect()
}

pub(crate) fn parameters(count: usize, shift: f64) -> Vec<f64> {
    (0..count)
        .map(|k| 0.11 * (k as f64 + 1. + shift).sin() + 0.03)
        .collect()
}

/// The number-sector problem and its tapered sector, from one Hamiltonian.
pub(crate) fn cases(ctx: &Context) -> Vec<(&'static str, QuantumProblem, QuantumProblem)> {
    let model = molecule(ctx, "H2");
    let plain = model.problem_with(ctx, &options(true, false)).unwrap();
    let tapered = model.problem_with(ctx, &options(true, true)).unwrap();
    let (water, _) = c2v(ctx, &WATER, [4, 4]);
    let tapered_water = water.with_taper().unwrap();
    vec![("H2", plain, tapered), ("C2v water", water, tapered_water)]
}

#[test]
fn the_tapered_sector_gives_the_untapered_energy_and_gradient_at_equal_parameters() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for (name, plain, tapered) in cases(&ctx) {
        let kept = kept_indices(&plain, &tapered);
        let count = kept.len().min(6);
        assert!(count > 0, "{name}: a generator survives");
        let theta = parameters(count, 0.);
        let local: Vec<usize> = (0..count).collect();
        for trotter in [false, true] {
            let a = plain.evaluate(&kept[..count], &theta, trotter).unwrap();
            let b = tapered.evaluate(&local, &theta, trotter).unwrap();
            let gradient = a
                .gradient
                .iter()
                .zip(&b.gradient)
                .map(|(x, y)| (x - y).abs())
                .fold(0f64, f64::max);
            println!(
                "{name} trotter={trotter}: {} -> {} determinants, |dE| {:.1e}, |dgrad| {gradient:.1e}",
                plain.basis.as_ref().unwrap().len(),
                tapered.basis.as_ref().unwrap().len(),
                (a.energy - b.energy).abs()
            );
            assert!((a.energy - b.energy).abs() < 1e-10, "{name}: energy");
            assert!(gradient < 1e-10, "{name}: gradient miss {gradient:e}");
        }
        let reference = |p: &QuantumProblem| p.evaluate(&[], &[], true).unwrap().energy;
        assert!((reference(&plain) - reference(&tapered)).abs() < 1e-11);
    }
}

#[test]
fn the_tapered_sector_gives_the_untapered_densities_spin_and_transition_densities() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for (name, plain, tapered) in cases(&ctx) {
        let kept = kept_indices(&plain, &tapered);
        let count = kept.len().min(6);
        let local: Vec<usize> = (0..count).collect();
        let (theta, other) = (parameters(count, 0.), parameters(count, 2.));
        let state = |p: &QuantumProblem, indices: &[usize], t: &[f64]| {
            p.evaluate(indices, t, true).unwrap().state
        };
        let (a, b) = (
            state(&plain, &kept[..count], &theta),
            state(&tapered, &local, &theta),
        );
        let (a2, b2) = (
            state(&plain, &kept[..count], &other),
            state(&tapered, &local, &other),
        );
        let (want, got) = (
            plain.rdms(a.complex128().unwrap(), true).unwrap(),
            tapered.rdms(b.complex128().unwrap(), true).unwrap(),
        );
        let one = difference(want.one.as_slice(), got.one.as_slice());
        let two = difference(
            want.two.as_ref().unwrap().as_slice(),
            got.two.as_ref().unwrap().as_slice(),
        );
        let spin = (plain.spin_squared(a.complex128().unwrap()).unwrap()
            - tapered.spin_squared(b.complex128().unwrap()).unwrap())
        .abs();
        let (want, got) = (
            plain
                .transition_rdms(a.complex128().unwrap(), a2.complex128().unwrap())
                .unwrap(),
            tapered
                .transition_rdms(b.complex128().unwrap(), b2.complex128().unwrap())
                .unwrap(),
        );
        let transition_one = difference(want.one.as_slice(), got.one.as_slice());
        let transition_two = difference(want.two.as_slice(), got.two.as_slice());
        println!(
            "{name}: |d1RDM| {one:.1e}, |d2RDM| {two:.1e}, |dS2| {spin:.1e}, transition {transition_one:.1e} {transition_two:.1e}"
        );
        assert!(one < 1e-12 && two < 1e-12, "{name}: RDMs {one:e} {two:e}");
        assert!(spin < 1e-12, "{name}: S^2 {spin:e}");
        assert!(
            transition_one < 1e-12 && transition_two < 1e-12,
            "{name}: transition RDMs {transition_one:e} {transition_two:e}"
        );
    }
}

/// The subspace methods read the determinants of a tapered sector back to the untapered encoding
/// (`expand_bits`): the ground and the second root of H2 are the number sector's.
#[test]
fn the_subspace_roots_of_a_tapered_sector_are_the_number_sectors() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let model = molecule(&ctx, "H2");
    let plain = model.problem_with(&ctx, &options(true, false)).unwrap();
    let tapered = model.problem_with(&ctx, &options(true, true)).unwrap();
    let solve = SolveOptions {
        optimizer: Options {
            method: Method::Bfgs,
            tolerance: Some(1e-12),
            ..Default::default()
        },
        ..Default::default()
    };
    let a = plain.solve_subspace(&solve, &[1.0], None).unwrap().energies[0];
    let b = tapered
        .solve_subspace(&solve, &[1.0], None)
        .unwrap()
        .energies[0];
    println!("H2 subspace ground: {a:+.12} / {b:+.12}");
    assert!((a - b).abs() < 1e-9, "{a} against {b}");
    let two = tapered
        .solve_subspace(&solve, &[2.0, 1.0], None)
        .unwrap()
        .energies;
    assert!(two.len() == 2 && two[0] <= two[1]);
}

#[test]
fn the_whole_tapered_register_is_what_it_was_with_the_sector_off() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let model = molecule(&ctx, "H2");
    let plain = model.problem_with(&ctx, &options(true, false)).unwrap();
    let whole = model.problem_with(&ctx, &options(false, true)).unwrap();
    let basis = whole.basis.as_ref().unwrap();
    assert!(basis.is_register() && basis.len() == 1 << whole.n_qubits());
    let kept = kept_indices(&plain, &whole);
    let theta = parameters(kept.len(), 0.);
    let local: Vec<usize> = (0..kept.len()).collect();
    let a = plain.evaluate(&kept, &theta, true).unwrap();
    let b = whole.evaluate(&local, &theta, true).unwrap();
    assert!((a.energy - b.energy).abs() < 1e-11);
    // Its densities are lifted through the Cliffords, not the signed map: the same numbers.
    let want = plain.rdms(a.state.complex128().unwrap(), true).unwrap();
    let got = whole.rdms(b.state.complex128().unwrap(), true).unwrap();
    assert!(difference(want.one.as_slice(), got.one.as_slice()) < 1e-12);
}

#[test]
fn the_hamiltonian_variational_ansatz_runs_on_a_tapered_register_at_the_untapered_energy() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let model = molecule(&ctx, "H2");
    let plain = model.problem_with(&ctx, &options(false, false)).unwrap();
    let tapered = model.problem_with(&ctx, &options(false, true)).unwrap();
    assert!(tapered.taper.is_some() && tapered.n_qubits() < plain.n_qubits());
    for evolution in ["exact", "trotter"] {
        let hva = HvaOptions {
            layers: 2,
            evolution: evolution.into(),
            order: 2,
            steps: 1,
            seed_angle: 0.1,
        };
        let a = plain.with_hva(&hva).unwrap();
        let b = tapered.with_hva(&hva).unwrap();
        assert_eq!(a.pool.len(), b.pool.len(), "{evolution}: the groups");
        assert!(b.taper.is_some() && b.hva.is_some());
        let indices: Vec<usize> = (0..a.pool.len()).collect();
        let theta = parameters(indices.len(), 0.5);
        let (ea, eb) = (
            a.evaluate(&indices, &theta, true).unwrap().energy,
            b.evaluate(&indices, &theta, true).unwrap().energy,
        );
        println!(
            "HVA {evolution}: {} -> {} qubits, E {ea:+.12} / {eb:+.12}",
            a.n_qubits(),
            b.n_qubits()
        );
        // The exact exponentials of the groups are the same operators on both registers. A
        // product formula applies its stages in the order of the terms, and tapering may permute
        // that order (it merges strings and the sort key is the tapered mask), so a Trotter
        // energy of another case could differ. On this one-qubit H2 case both registers
        // agree at 1e-10, which is what is pinned for both evolutions: finite numbers and the
        // equality (a NaN fails the first assertion, not the comparison).
        assert!(ea.is_finite() && eb.is_finite(), "{evolution}: {ea} {eb}");
        assert!((ea - eb).abs() < 1e-10, "{evolution}: {ea} against {eb}");
    }
    // A tapered sector refuses the ansatz by name: its stages leave the number sector.
    let sector = model.problem_with(&ctx, &options(true, true)).unwrap();
    let error = sector
        .with_hva(&HvaOptions::default())
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(error.contains("whole tapered register"), "{error}");
}

/// The untapered ansatz re-checks every group against the crystal momentum the problem carries.
/// On a tapered register that check reads no determinant charge, so the ansatz is refused by name
/// for a tapered problem with a crystal momentum instead of passing every group unchecked.
#[test]
fn the_hamiltonian_variational_ansatz_is_refused_on_a_tapered_register_with_a_crystal_momentum() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let model = molecule(&ctx, "H2");
    let momentum =
        mandacaru_algebra::CrystalMomentum::new([1, 1, 1], vec![[0, 0, 0]; model.m]).unwrap();
    // Untapered: the check runs, and the momentum-conserving groups of H2 pass it.
    let mut plain = model.problem_with(&ctx, &options(false, false)).unwrap();
    plain.restrict_momentum(&momentum).unwrap();
    plain.with_hva(&HvaOptions::default()).unwrap();
    // Tapered: refused, by name, with the momentum recorded on the problem.
    let mut tapered = model.problem_with(&ctx, &options(false, false)).unwrap();
    tapered.restrict_momentum(&momentum).unwrap();
    tapered.taper().unwrap();
    assert!(tapered.taper.is_some() && tapered.momentum.is_some());
    let error = tapered
        .with_hva(&HvaOptions::default())
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("does not combine with taper=True and a crystal momentum or point symmetry"),
        "{error}"
    );
}
