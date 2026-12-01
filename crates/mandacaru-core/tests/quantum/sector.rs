//! The symmetry-sector basis (`sector="symmetry"`): the number sector restricted to the
//! labels of the reference determinant (the Z2 parities of the Hamiltonian, the crystal momentum
//! and the Abelian point characters), built without listing the number sector.
//!
//! * The sizes agree with an independent enumeration of the number sector (`Taper::in_sector`,
//!   and a direct sum of the orbital momenta), and the classes of the hand counts.
//! * The restricted spectrum is a subset of the number-sector spectrum.
//! * At equal generators and parameters the energy and the gradients agree, and the generators
//!   the restriction dropped have a zero gradient.
//! * The density matrices of a state of the sector are the number sector's.
//! * What the restriction cannot hold is refused by name.
//!
//! The molecules are built here from their real-space integrals (HAO basis, a frozen core and an
//! active space), as in `tapering.rs`.
use mandacaru_algebra::{
    Basis, CrystalMomentum, CrystalPointSymmetry, Encoding, Operator, SectorLabels,
};
use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_molecular::{transform::Model, MolecularIntegrals, ScfOptions};
use mandacaru_quantum::{
    hva::HvaOptions,
    model::{Measurement, ModelProblem, ProblemOptions},
    tapering::Taper,
    QuantumProblem, Register, SolveOptions, Space,
};
use nalgebra::DMatrix;
use std::sync::Arc;

/// The model of H2 (0.74 Angstrom), LiH (1.595 Angstrom, frozen 1s core, the five other orbitals
/// active, one alpha and one beta electron) or water (frozen oxygen 1s, 6 active orbitals,
/// 4 + 4 electrons), centered on the grid so the point-group symmetry is exact on it.
pub(crate) fn molecule(ctx: &Context, name: &str) -> Arc<Model> {
    let center = 4.2;
    let (numbers, positions, electrons, frozen, active): (
        Vec<u8>,
        Vec<[f64; 3]>,
        usize,
        Vec<usize>,
        Vec<usize>,
    ) = match name {
        "H2" => (
            vec![1, 1],
            vec![
                [center, center, center - 0.37],
                [center, center, center + 0.37],
            ],
            1,
            vec![],
            vec![],
        ),
        "LiH" => (
            vec![3, 1],
            vec![
                [center, center, center - 0.7975],
                [center, center, center + 0.7975],
            ],
            2,
            vec![0],
            (1..6).collect(),
        ),
        _ => (
            vec![8, 1, 1],
            vec![
                [center, center, center],
                [center - 0.7569, center, center + 0.5859],
                [center + 0.7569, center, center + 0.5859],
            ],
            5,
            vec![0],
            (1..7).collect(),
        ),
    };
    let geometry = Geometry::new(
        numbers,
        positions,
        [[8.4, 0., 0.], [0., 8.4, 0.], [0., 0., 8.4]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.35 / 0.529177210903; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        r#"{"name":"HAO"}"#,
        "spectral",
        None,
        Default::default(),
    )
    .unwrap();
    let reference = integrals
        .mean_field(
            "rhf",
            [electrons, electrons],
            &ScfOptions {
                tolerance: 1e-12,
                ..Default::default()
            },
        )
        .unwrap();
    let model = reference.model(&integrals).unwrap();
    if frozen.is_empty() {
        model
    } else {
        // The active space is every orbital above the frozen core that the basis has.
        let active: Vec<usize> = active.into_iter().filter(|&i| i < model.m).collect();
        Arc::new(model.reduce(ctx, &frozen, &active).unwrap())
    }
}

fn options(symmetry_sector: bool) -> ProblemOptions {
    ProblemOptions {
        mapping: "jordan_wigner".into(),
        sector: true,
        symmetry_sector,
        dense: false,
        include_singles: true,
        sparse: false,
        pool: "fermionic".into(),
        precision: Precision::Float64,
        taper: false,
        register_free: false,
        measurement: Measurement::Qwc,
        bloch_momentum: None,
        whole_pool: None,
    }
}

/// The number-sector problem and the symmetry-sector problem of one model.
fn pair(ctx: &Context, model: &Model) -> (QuantumProblem, QuantumProblem) {
    (
        model.problem_with(ctx, &options(false)).unwrap(),
        model.problem_with(ctx, &options(true)).unwrap(),
    )
}

/// A model of `characters.len()` orbitals with the parities `(sigma, sigma')` of the C2v mirror
/// planes, and `particles` electrons: one-body levels, hoppings between orbitals of one irrep and
/// the interaction `a+_p(alpha) a+_q(beta) a_s(beta) a_r(alpha)` for the quadruples whose
/// characters multiply to one, so the Hamiltonian conserves the two particle numbers and the
/// total character of both mirrors. The real water Hamiltonian carries integral noise below the
/// cut (about 1e-10), so its classes are not known by hand: the counts the symmetry sector
/// makes are pinned on this Hamiltonian, where the classes are known, and the real water is
/// pinned against an enumeration (`z2_loop`) and in `tapering.rs`.
///
/// Returns the number-sector problem and the symmetry-sector problem built from the same
/// Hamiltonian.
pub(crate) fn c2v(
    ctx: &Context,
    characters: &[[bool; 2]],
    particles: [usize; 2],
) -> (QuantumProblem, QuantumProblem) {
    let m = characters.len();
    let encoding = || Encoding::new("jordan_wigner", 2 * m, particles).unwrap();
    let same = |p: usize, q: usize| characters[p] == characters[q];
    let trivial = |p: usize, q: usize, r: usize, s: usize| {
        (0..2).all(|plane| {
            [p, q, r, s]
                .iter()
                .filter(|&&o| characters[o][plane])
                .count()
                % 2
                == 0
        })
    };
    let mut terms = Vec::new();
    for p in 0..m {
        for spin in [0, m] {
            terms.push((
                vec![(spin + p, true), (spin + p, false)],
                C64::new(-1. + 0.3 * p as f64, 0.),
            ));
            for q in (p + 1..m).filter(|&q| same(p, q)) {
                let t = C64::new(-0.2 / (1 + q - p) as f64, 0.);
                terms.push((vec![(spin + p, true), (spin + q, false)], t));
                terms.push((vec![(spin + q, true), (spin + p, false)], t));
            }
        }
    }
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    if trivial(p, q, r, s) {
                        let u = 0.5 / (1 + p.abs_diff(r) + q.abs_diff(s)) as f64;
                        terms.push((
                            vec![(p, true), (m + q, true), (m + s, false), (r, false)],
                            C64::new(u, 0.),
                        ));
                    }
                }
            }
        }
    }
    let h = encoding().map_fermion(ctx, &terms).unwrap();
    let number = QuantumProblem::new_in(
        ctx,
        encoding(),
        h.copy_into(ctx).unwrap(),
        Space::Sector,
        false,
        true,
    )
    .unwrap();
    let mut restricted = QuantumProblem::new_in(
        ctx,
        encoding(),
        h,
        Space::Pauli {
            number_conserving: true,
        },
        false,
        true,
    )
    .unwrap();
    restricted
        .attach_register(Register::Symmetry, true)
        .unwrap();
    (number, restricted)
}

/// Water's six active orbitals (2a1, 1b2, 3a1, 1b1, 4a1, 2b2) with 4 + 4 electrons, and the
/// widened LiH's five (three sigma, one pi in each plane) with 1 + 1.
pub(crate) const WATER: [[bool; 2]; 6] = [
    [false, false],
    [false, true],
    [false, false],
    [true, false],
    [false, false],
    [false, true],
];
pub(crate) const LIH: [[bool; 2]; 5] = [
    [false, false],
    [false, false],
    [false, false],
    [true, false],
    [false, true],
];

/// The kets of the number sector in the Z2 sector of the reference, by the independent loop
/// over the whole number sector with `Taper::in_sector` (the generators of `Taper::find`, the
/// search the sector shares with the tapering).
fn z2_loop(ctx: &Context, number: &QuantumProblem) -> Vec<u64> {
    let taper = Taper::find(ctx, &number.hamiltonian, number.encoding.reference())
        .unwrap()
        .expect("a Z2 symmetry beyond the identity");
    number
        .basis
        .as_ref()
        .unwrap()
        .indices
        .as_slice()
        .iter()
        .copied()
        .filter(|&ket| taper.in_sector(ket))
        .collect()
}

fn dense_spectrum(ctx: &Context, problem: &QuantumProblem) -> Vec<f64> {
    let basis = problem.basis.as_ref().unwrap();
    let d = basis.len();
    let dense = problem.hamiltonian.dense(ctx, basis).unwrap();
    let matrix = DMatrix::from_fn(d, d, |i, j| dense.as_slice()[i * d + j]);
    let mut values: Vec<f64> = matrix
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .collect();
    values.sort_by(f64::total_cmp);
    values
}

#[test]
fn the_symmetry_sector_counts_match_an_independent_enumeration() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    // H2 and water from their real-space integrals, and the C2v models whose classes are known:
    // the real water's sector is counted against the enumeration only, and the 65 is pinned on
    // the C2v model.
    let mut cases = Vec::new();
    for name in ["H2", "H2O"] {
        let model = molecule(&ctx, name);
        let (number, restricted) = pair(&ctx, &model);
        let hand = if name == "H2" { Some(2) } else { None };
        cases.push((name, number, restricted, hand));
    }
    for (name, characters, particles, hand) in [
        ("C2v water", &WATER[..], [4, 4], 65),
        ("C2v LiH", &LIH[..], [1, 1], 11),
    ] {
        let (number, restricted) = c2v(&ctx, characters, particles);
        cases.push((name, number, restricted, Some(hand)));
    }
    for (name, number, restricted, hand) in cases {
        let expected = z2_loop(&ctx, &number);
        let number_size = number.basis.as_ref().unwrap().len();
        let basis = restricted.basis.as_ref().unwrap();
        println!(
            "{name}: number sector {number_size} -> symmetry sector {}",
            basis.len()
        );
        if let Some(hand) = hand {
            assert_eq!(expected.len(), hand, "{name}: the hand count");
        }
        assert_eq!(basis.indices.as_slice(), expected.as_slice(), "{name}");
        // A restriction that removes nothing ("none found") leaves the plain number sector, and
        // the problem holds no symmetry sector.
        match &restricted.symmetry_sector {
            Some(sector) => {
                assert!(basis.len() < number_size, "{name}: a restriction gains");
                assert_eq!(sector.number_dimension, number_size, "{name}");
            }
            None => assert_eq!(basis.len(), number_size, "{name}: none found"),
        }
        assert_eq!(restricted.number_dimension().unwrap(), number_size);
        assert!(!basis.is_register());
        // The reference is in the sector, and the labels agree with `Taper::in_sector` on all of
        // the number sector's determinants.
        let labels = restricted
            .symmetry_labels()
            .unwrap()
            .expect("the Z2 parities are labels");
        let mut scratch = Default::default();
        for &ket in number.basis.as_ref().unwrap().indices.as_slice() {
            let taper_says = expected.binary_search(&ket).is_ok();
            let labels_say = labels.contains(
                &restricted.encoding,
                restricted.encoding.decode(ket),
                &mut scratch,
            );
            assert_eq!(taper_says, labels_say, "{name}: determinant {ket:b}");
        }
    }
}

#[test]
fn the_restricted_spectrum_is_a_subset_of_the_number_sector_spectrum() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let model = molecule(&ctx, "H2");
    let mut cases = vec![("H2", pair(&ctx, &model))];
    cases.push(("C2v water", c2v(&ctx, &WATER, [4, 4])));
    for (name, (number, restricted)) in cases {
        let all = dense_spectrum(&ctx, &number);
        let part = dense_spectrum(&ctx, &restricted);
        assert!(
            part.len() < all.len(),
            "{name}: the restriction removed nothing"
        );
        let mut worst = 0f64;
        for e in &part {
            let nearest = all
                .iter()
                .map(|a| (a - e).abs())
                .fold(f64::INFINITY, f64::min);
            worst = worst.max(nearest);
        }
        println!(
            "{name}: {} of {} eigenvalues, worst distance to the number sector's {worst:.2e}",
            part.len(),
            all.len()
        );
        assert!(worst < 1e-10, "{name}: {worst}");
        if name == "H2" {
            assert!(
                (part[0] - all[0]).abs() < 1e-10,
                "{name}: the ground state is in the reference's sector"
            );
        }
    }
}

/// `(indices, parameters)` of the generators of `labels` in `problem`'s pool.
fn indices_of(problem: &QuantumProblem, labels: &[String]) -> Vec<usize> {
    labels
        .iter()
        .map(|label| {
            problem
                .pool
                .iter()
                .position(|g| &g.label == label)
                .unwrap_or_else(|| panic!("generator {label} is in the pool"))
        })
        .collect()
}

/// The energy and the gradients of the first `count` kept generators at equal parameters agree,
/// and every dropped generator has a zero gradient on that state.
fn compare_at_equal_parameters(case: &str, number: &QuantumProblem, restricted: &QuantumProblem) {
    let kept: Vec<String> = restricted
        .pool
        .iter()
        .step_by((restricted.pool.len() / 4).max(1))
        .take(4)
        .map(|g| g.label.clone())
        .collect();
    let parameters: Vec<f64> = [0.11, -0.07, 0.05, -0.03][..kept.len()].to_vec();
    let a = number
        .evaluate(&indices_of(number, &kept), &parameters, false)
        .unwrap();
    let b = restricted
        .evaluate(&indices_of(restricted, &kept), &parameters, false)
        .unwrap();
    println!(
        "{case}: pool {} -> {} ({} dropped), E {:+.12} / {:+.12}",
        number.pool.len(),
        restricted.pool.len(),
        restricted.dropped.len(),
        a.energy,
        b.energy
    );
    assert!((a.energy - b.energy).abs() < 1e-12, "{case}: energy");
    for (x, y) in a.gradient.iter().zip(&b.gradient) {
        assert!((x - y).abs() < 1e-12, "{case}: gradient {x} against {y}");
    }
    // A dropped generator appended at zero: its gradient on the state of the kept ones.
    // The number problem keeps the integral noise the sector removed, which a dropped generator
    // can couple: its gradient is zero up to `2 |noise|_1 |G|_1`, the report's norm.
    let noise = restricted
        .symmetry_sector
        .as_ref()
        .and_then(|sector| sector.cut)
        .map_or(0., |cut| cut.norm);
    let mut checked = 0;
    for (index, label) in restricted.dropped.iter().take(3) {
        let weight: f64 = number.pool[*index]
            .operator
            .terms
            .iter()
            .map(|t| t.coefficient.norm())
            .sum();
        let bound = 1e-12 + 2. * noise * weight;
        let mut labels = kept.clone();
        labels.push(label.clone());
        let mut theta = parameters.clone();
        theta.push(0.);
        let with = number
            .evaluate(&indices_of(number, &labels), &theta, false)
            .unwrap();
        let last = *with.gradient.last().unwrap();
        println!("{case}: dropped {label} has gradient {last:.3e} (bound {bound:.3e})");
        assert!(
            last.abs() < bound,
            "{case}: dropped {label} has gradient {last}"
        );
        for (x, y) in with.gradient.iter().zip(&a.gradient) {
            assert!((x - y).abs() < 1e-12, "{case}: kept gradients move");
        }
        checked += 1;
    }
    assert!(
        checked > 0 || restricted.dropped.is_empty(),
        "{case}: a dropped generator was checked"
    );
}

/// The hopping and interaction Hamiltonian of four Bloch orbitals with momenta `orbital_k` on
/// `mesh` (8 qubits, two alpha and two beta electrons), and its number-sector problem in the
/// Pauli space with the momentum and point characters attached.
pub(crate) fn chain(
    ctx: &Context,
    mesh: [usize; 3],
    orbital_k: &[[i64; 3]],
) -> (Encoding, Operator) {
    let encoding = Encoding::new("jordan_wigner", 8, [2, 2]).unwrap();
    let eps = [-2.0, -0.8, 0.4, 0.9];
    let m = 4;
    let mut terms = Vec::new();
    for p in 0..m {
        terms.push((vec![(p, true), (p, false)], C64::new(eps[p], 0.)));
        terms.push((vec![(m + p, true), (m + p, false)], C64::new(eps[p], 0.)));
    }
    let conserves = |p: usize, q: usize, r: usize, s: usize| {
        (0..3).all(|a| {
            (orbital_k[p][a] + orbital_k[q][a] - orbital_k[r][a] - orbital_k[s][a])
                .rem_euclid(mesh[a] as i64)
                == 0
        })
    };
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    if conserves(p, q, r, s) {
                        terms.push((
                            vec![(p, true), (m + q, true), (m + s, false), (r, false)],
                            C64::new(1.6 / m as f64, 0.),
                        ));
                    }
                }
            }
        }
    }
    let operator = encoding.map_fermion(ctx, &terms).unwrap();
    (encoding, operator)
}

/// The independent count: the number sector's determinants with the reference's total momentum
/// (summed straight from the orbital momenta) and its Z2 signs.
fn momentum_loop(
    number: &QuantumProblem,
    mesh: [usize; 3],
    orbital_k: &[[i64; 3]],
    taper: Option<&Taper>,
) -> Vec<u64> {
    let total = |occupation: u64| -> [i64; 3] {
        let mut sum = [0i64; 3];
        for mode in 0..8 {
            if occupation >> (7 - mode) & 1 == 1 {
                for a in 0..3 {
                    sum[a] += orbital_k[mode % 4][a];
                }
            }
        }
        sum.iter()
            .zip(&mesh)
            .map(|(s, &extent)| s.rem_euclid(extent as i64))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    };
    let target = total(number.encoding.decode(number.encoding.reference()));
    number
        .basis
        .as_ref()
        .unwrap()
        .indices
        .as_slice()
        .iter()
        .copied()
        .filter(|&ket| {
            total(number.encoding.decode(ket)) == target && taper.is_none_or(|t| t.in_sector(ket))
        })
        .collect()
}

#[test]
fn the_symmetry_sector_holds_at_equal_parameters_on_the_molecules_and_the_bloch_toys() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    // The real molecules (water's noise below the cut leaves the sector its spatial Z2) and the
    // C2v models with the hand counts.
    let mut cases = Vec::new();
    for name in ["H2", "LiH", "H2O"] {
        let model = molecule(&ctx, name);
        cases.push((name, pair(&ctx, &model), None));
    }
    cases.push(("C2v water", c2v(&ctx, &WATER, [4, 4]), Some((225, 65))));
    cases.push(("C2v LiH", c2v(&ctx, &LIH, [1, 1]), Some((25, 11))));
    for (name, (number, restricted), hand) in cases {
        let sizes = (
            number.basis.as_ref().unwrap().len(),
            restricted.basis.as_ref().unwrap().len(),
        );
        println!("{name}: {} -> {}", sizes.0, sizes.1);
        assert_eq!(
            restricted.basis.as_ref().unwrap().indices.as_slice(),
            z2_loop(&ctx, &number).as_slice(),
            "{name}"
        );
        if let Some(hand) = hand {
            assert_eq!(sizes, hand, "{name}: the hand count");
        }
        compare_at_equal_parameters(name, &number, &restricted);
    }
    // Two Bloch toys: four orbitals on a 4-mesh (momenta 0..3) and on a 2-mesh (two orbitals at
    // each of the momenta 0 and 1). The hand counts are the classes of the alpha and beta
    // strings: 10 and 20 determinants of the 36 of the number sector.
    for (mesh, momenta, hand) in [([4, 1, 1], [0, 1, 2, 3], 10), ([2, 1, 1], [0, 1, 0, 1], 20)] {
        let orbital_k: Vec<[i64; 3]> = momenta.iter().map(|&k| [k, 0, 0]).collect();
        let momentum = CrystalMomentum::new(mesh, orbital_k.clone()).unwrap();
        let (encoding, h) = chain(&ctx, mesh, &orbital_k);
        let mut number = QuantumProblem::new_in(
            &ctx,
            Encoding::new("jordan_wigner", 8, [2, 2]).unwrap(),
            h.copy_into(&ctx).unwrap(),
            Space::Sector,
            false,
            true,
        )
        .unwrap();
        number = number.with_momentum(&momentum).unwrap();
        // Momentum alone: the classes of the strings, against the hand count.
        let by_momentum = SectorLabels::new(&encoding, &[], Some(&momentum), None).unwrap();
        let momentum_only = Basis::in_sector(&ctx, &encoding, &by_momentum, false).unwrap();
        assert_eq!(momentum_only.len(), hand, "mesh {mesh:?}: the hand count");
        assert_eq!(
            momentum_only.indices.as_slice(),
            momentum_loop(&number, mesh, &orbital_k, None).as_slice()
        );
        // With the Z2 parities of the Hamiltonian as well, through the deferred problem.
        let mut deferred = QuantumProblem::new_in(
            &ctx,
            encoding,
            h,
            Space::Pauli {
                number_conserving: true,
            },
            false,
            true,
        )
        .unwrap()
        .with_momentum(&momentum)
        .unwrap();
        deferred.attach_register(Register::Symmetry, true).unwrap();
        let taper = Taper::find(&ctx, &number.hamiltonian, number.encoding.reference()).unwrap();
        let expected = momentum_loop(&number, mesh, &orbital_k, taper.as_ref());
        let basis = deferred.basis.as_ref().unwrap();
        println!(
            "mesh {mesh:?}: 36 -> {hand} (momentum) -> {} (with the Z2 parities)",
            basis.len()
        );
        assert_eq!(basis.indices.as_slice(), expected.as_slice());
        assert!(
            deferred.dense.is_some(),
            "the dense matrix of the restriction"
        );
        compare_at_equal_parameters(&format!("chain {mesh:?}"), &number, &deferred);
        // The point characters `exp(2 pi i k / 4)` of the 4-mesh are its momentum again: the
        // sector does not change.
        if mesh[0] == 4 {
            let i = C64::new(0., 1.);
            let symmetry = CrystalPointSymmetry::new(
                vec!["C4".into()],
                vec![vec![C64::new(1., 0.), i, -C64::new(1., 0.), -i]],
            )
            .unwrap();
            let labels =
                SectorLabels::new(&number.encoding, &[], Some(&momentum), Some(&symmetry)).unwrap();
            assert_eq!(labels.order(), 4);
            let both = Basis::in_sector(&ctx, &number.encoding, &labels, false).unwrap();
            assert_eq!(both.indices.as_slice(), momentum_only.indices.as_slice());
        }
    }
}

#[test]
fn the_density_matrices_of_a_state_of_the_sector_are_the_number_sectors() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (number, restricted) = c2v(&ctx, &WATER, [4, 4]);
    let kept: Vec<String> = restricted
        .pool
        .iter()
        .step_by((restricted.pool.len() / 3).max(1))
        .take(3)
        .map(|g| g.label.clone())
        .collect();
    let parameters = [0.13, -0.09, 0.06];
    let state_n = number
        .prepare_state(&indices_of(&number, &kept), &parameters, false)
        .unwrap();
    let state_r = restricted
        .prepare_state(&indices_of(&restricted, &kept), &parameters, false)
        .unwrap();
    let a = number.rdms(state_n.complex128().unwrap(), true).unwrap();
    let b = restricted
        .rdms(state_r.complex128().unwrap(), true)
        .unwrap();
    let worst = |x: &[C64], y: &[C64]| {
        x.iter()
            .zip(y)
            .map(|(p, q)| (p - q).norm())
            .fold(0f64, f64::max)
    };
    let one = worst(a.one.as_slice(), b.one.as_slice());
    let two = worst(
        a.two.as_ref().unwrap().as_slice(),
        b.two.as_ref().unwrap().as_slice(),
    );
    println!("C2v water RDMs: one-body {one:.2e}, two-body {two:.2e}");
    assert!(one < 1e-12 && two < 1e-12, "{one} {two}");
    let spin = |p: &QuantumProblem, s: &mandacaru_algebra::State| {
        p.spin_squared(s.complex128().unwrap()).unwrap()
    };
    assert!((spin(&number, &state_n) - spin(&restricted, &state_r)).abs() < 1e-12);
}

#[test]
fn what_the_restriction_cannot_hold_is_refused_by_name() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let model = molecule(&ctx, "H2");
    let (number, mut restricted) = pair(&ctx, &model);
    // A generator that changes a Z2 parity leaves the sector: the basis refuses it.
    let (index, label) = restricted
        .dropped
        .first()
        .cloned()
        .expect("a dropped generator");
    let leaking = &number.pool[index];
    assert_eq!(leaking.label, label);
    let error = restricted.check_invariant(&leaking.operator).unwrap_err();
    assert!(
        error.to_string().contains("does not preserve"),
        "leaking generator: {error}"
    );
    // The Hamiltonian and every kept generator pass the same check.
    restricted.check_invariant(&restricted.hamiltonian).unwrap();
    for generator in &restricted.pool {
        restricted.check_invariant(&generator.operator).unwrap();
    }
    // A pool chosen, a copy, a Hamiltonian-variational ansatz, a tapering and a second register
    // after the restriction would each lose or contradict it.
    let refusals = [
        (
            "use_pool",
            restricted.use_pool("ceo", true).unwrap_err(),
            "choose the pool before the symmetry sector: the basis was restricted to the sector \
             with the pool in hand, and a new pool is not checked against it",
        ),
        (
            "momentum",
            restricted
                .with_momentum(&CrystalMomentum::new([1, 1, 1], vec![[0; 3]; 2]).unwrap())
                .map(|_| ())
                .unwrap_err(),
            "apply momentum pool filtering before the symmetry sector: a copy would rebuild the \
             whole number sector and lose the restriction",
        ),
        (
            "with_hva",
            restricted
                .with_hva(&HvaOptions::default())
                .map(|_| ())
                .unwrap_err(),
            "the Hamiltonian-variational ansatz is rebuilt on the whole register, and its \
             Trotter stages leave the number sector: it does not combine with the symmetry \
             sector",
        ),
        (
            "use_hva",
            restricted.use_hva(2, "exact", 1, 1, 0.05).unwrap_err(),
            "the Hamiltonian-variational ansatz does not combine with the symmetry sector: its \
             Trotter stages leave the sector the basis was restricted to",
        ),
        (
            "taper",
            restricted.taper().unwrap_err(),
            "the symmetry sector was attached to the untapered register: taper first and attach \
             the symmetry sector to the tapered problem",
        ),
        (
            "second register",
            restricted
                .attach_register(Register::Symmetry, false)
                .unwrap_err(),
            "this problem already holds a register",
        ),
    ];
    for (what, error, message) in &refusals {
        let text = error.to_string();
        println!("{what}: {text}");
        assert!(text.contains(message), "{what}: {text}");
    }
    // The option table of the space: a shot-based run and no number sector are each named; the
    // symmetry sector builds no register until it is attached (a tapered register too).
    for (register_free, sector, word) in
        [(true, true, "shot-based"), (false, false, "number sector")]
    {
        let error = Space::requested(register_free, sector, true).unwrap_err();
        assert!(error.to_string().contains(word), "{error}");
    }
    assert_eq!(Space::requested(false, true, false).unwrap(), Space::Sector);
    assert_eq!(
        Space::requested(false, true, true).unwrap(),
        Space::Pauli {
            number_conserving: true
        }
    );
    // A character that is not a root of unity of small order cannot be a label.
    let phase = C64::new(0.1f64.cos(), 0.1f64.sin());
    let symmetry =
        CrystalPointSymmetry::new(vec!["R".into()], vec![vec![C64::new(1., 0.), phase]]).unwrap();
    let error = symmetry.exponents().unwrap_err();
    assert!(error.to_string().contains("root of unity"), "{error}");
    let cube = C64::new(
        (2.0 * std::f64::consts::PI / 3.).cos(),
        (2.0 * std::f64::consts::PI / 3.).sin(),
    );
    let exponents = CrystalPointSymmetry::new(
        vec!["C3".into(), "C2".into()],
        vec![
            vec![C64::new(1., 0.), cube, cube * cube],
            vec![C64::new(1., 0.), -C64::new(1., 0.), C64::new(1., 0.)],
        ],
    )
    .unwrap()
    .exponents()
    .unwrap();
    assert_eq!(exponents, (6, vec![vec![0, 2, 4], vec![0, 3, 0]]));
}

/// The spinor branch of `Basis::in_sector` (the total-number sector, listed by Gosper's hack
/// twice) on a four-spinor toy, against an independent loop over every word; and the refusals of
/// `Basis::from_kets`.
#[test]
fn the_spinor_sector_and_the_kets_of_a_basis_are_pinned() {
    let ctx = Context::new(Some(1), 1 << 28).unwrap();
    let encoding = Encoding::new("jordan_wigner", 4, [1, 1]).unwrap();
    // The parity of the first two spinors, the reference's value: exactly one of them is occupied.
    let mask = 0b1100u64;
    let labels = SectorLabels::new(&encoding, &[mask], None, None).unwrap();
    let parity = |word: u64| (word & mask).count_ones() % 2;
    let mut expected: Vec<u64> = (0..16u64)
        .filter(|w| w.count_ones() == 2)
        .map(|w| encoding.encode(w))
        .filter(|&ket| parity(ket) == parity(encoding.reference()))
        .collect();
    expected.sort_unstable();
    assert_eq!(
        expected.len(),
        4,
        "the toy: 6 determinants, 4 in the sector"
    );
    let basis = Basis::in_sector(&ctx, &encoding, &labels, true).unwrap();
    assert_eq!(basis.indices.as_slice(), expected.as_slice());
    assert!(!basis.is_register());
    assert_eq!(
        basis.indices.as_slice()[basis.reference],
        encoding.reference()
    );
    // `from_kets`: the same kets build the same basis; the refusals are by name.
    let kets = |values: &[u64]| {
        let mut buffer = ctx.allocate::<u64>(values.len()).unwrap();
        buffer.as_mut_slice().copy_from_slice(values);
        buffer
    };
    let reference = encoding.reference();
    let rebuilt = Basis::from_kets(&ctx, 4, kets(&expected), reference).unwrap();
    assert_eq!(rebuilt.indices.as_slice(), basis.indices.as_slice());
    assert_eq!(rebuilt.reference, basis.reference);
    let mut reversed = expected.clone();
    reversed.reverse();
    for (what, values, reference, word) in [
        ("unsorted", reversed, reference, "strictly increasing"),
        (
            "repeated",
            vec![expected[0], expected[0], expected[1]],
            reference,
            "strictly increasing",
        ),
        (
            "too wide",
            vec![expected[0], 1 << 4],
            reference,
            "fit the register",
        ),
        (
            "no reference",
            vec![expected[0], expected[1]],
            0,
            "reference absent",
        ),
    ] {
        let error = Basis::from_kets(&ctx, 4, kets(&values), reference).unwrap_err();
        assert!(error.to_string().contains(word), "{what}: {error}");
    }
}

/// A checkpoint of the symmetry sector resumes only in it: the number sector's problem of the
/// same Hamiltonian refuses it with the exact message of the sector record.
#[test]
fn a_checkpoint_of_the_symmetry_sector_does_not_resume_in_the_number_sector() {
    use mandacaru_core::persistence::checkpoint;
    let ctx = Context::new(Some(1), 1 << 28).unwrap();
    let model = molecule(&ctx, "H2");
    let (number, restricted) = pair(&ctx, &model);
    assert!(restricted.symmetry_sector.is_some() && number.symmetry_sector.is_none());
    let energy = restricted.evaluate(&[], &[], true).unwrap().energy;
    let document = checkpoint(
        &ctx,
        &restricted,
        &[],
        &[],
        true,
        "adapt-vqe",
        serde_json::json!({}),
        energy,
    )
    .unwrap();
    let error = document
        .resume(&number, &SolveOptions::default())
        .err()
        .expect("another sector")
        .to_string();
    assert!(
        error.contains(
            "checkpoint symmetry sector differs from the problem's: resume with the same sector \
             option"
        ),
        "{error}"
    );
}
