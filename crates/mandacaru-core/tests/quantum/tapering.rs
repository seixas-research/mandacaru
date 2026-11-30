//! MG-Q7: Z2 tapering (`quantum::tapering`) on H2, LiH and H2O under every mapping, with the
//! Hamiltonians built here from their real-space integrals (HAO basis, a frozen core and an
//! active space for LiH and water): the generators found commute with the Hamiltonian, the
//! tapered Hamiltonian is narrower by exactly their number, the reference determinant has the
//! same energy on both registers, and the tapered register's lowest eigenvalue equals the
//! untapered one (the reference's sector holds the ground state) where the untapered register
//! is small enough to diagonalize.
//!
//! SY-3.3a (defect SD-9): the generator search reads only the terms at or above `TAPER_CUT`, and
//! says what it dropped. A synthetic Hamiltonian with a known spatial Z2 and a 1e-10 noise term
//! that breaks it keeps the generator and reports the loss; a noise norm above
//! `TAPER_DROP_BOUND` is refused by name; the coarse 0.35 Angstrom water pins the cut on a real
//! molecule (788 sub-cut terms, 12 to 9 qubits). SD-10: aligned HAO water on the 0.20 Angstrom grid
//! tapers past the two number parities (12 to 8) and its tapered ground energy is the ground
//! energy of the reference's symmetry sector.
use mandacaru_algebra::{Basis, Encoding, Operator};
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use mandacaru_quantum::{
    tapering::{GeneratorKind, Taper, TAPER_CUT, TAPER_DROP_BOUND},
    QuantumProblem, Register, Space,
};

/// `(hamiltonian, encoding)` of a molecule under `mapping`: H2 at 0.74 Angstrom (2 orbitals),
/// LiH at 1.595 Angstrom (frozen 1s core, the bond orbital pair active) and water (frozen
/// oxygen 1s, 6 active orbitals, 4 + 4 electrons), each centered on the grid so the point-group
/// symmetry is exact on it. `"H2O"` is on the 0.20 Angstrom grid: on 0.35 Angstrom its closed-shell
/// state breaks both mirrors (SD-10, `molecular/orbital_irreps.rs`) and keeps only the twofold
/// axis, so it tapers to 9 qubits and not to the 8 of its C2v. `"H2O_coarse"` is that 0.35
/// Angstrom water, kept for the SD-9 cut test.
fn molecule(ctx: &Context, name: &str, mapping: &str) -> (Operator, Encoding) {
    let center = 4.2;
    let spacing = if name == "H2O" { 0.20 } else { 0.35 };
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
            vec![1, 2],
        ),
        "H2O" | "H2O_coarse" => (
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
        other => panic!("no molecule named {other:?} (H2, LiH, H2O, H2O_coarse)"),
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
        SpatialGrid::from_geometry(&geometry, [spacing / 0.529177210903; 3], false, false).unwrap();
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
    let (m, particles, operator) = if frozen.is_empty() {
        (
            model.m,
            model.particles,
            model.operator(ctx, mapping).unwrap(),
        )
    } else {
        let reduced = model.reduce(ctx, &frozen, &active).unwrap();
        (
            reduced.m,
            reduced.particles,
            reduced.operator(ctx, mapping).unwrap(),
        )
    };
    (operator, Encoding::new(mapping, 2 * m, particles).unwrap())
}

fn label(n: usize, mask: u64) -> String {
    (0..n)
        .map(|j| {
            if mask & (1 << (n - 1 - j)) != 0 {
                'Z'
            } else {
                'I'
            }
        })
        .collect()
}

fn lowest(ctx: &Context, operator: &Operator) -> f64 {
    let n = operator.n;
    let basis = Basis::register(ctx, n).unwrap();
    let dense = operator.dense(ctx, &basis).unwrap();
    let size = 1 << n;
    let matrix = nalgebra::DMatrix::from_fn(size, size, |i, j| dense.as_slice()[i * size + j]);
    matrix
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .fold(f64::INFINITY, |m, &e| m.min(e))
}

/// The expectation of an operator on the computational state `bits`: only its Z-type terms
/// contribute.
fn diagonal(operator: &Operator, bits: u64) -> f64 {
    let n = operator.n;
    operator
        .labels()
        .iter()
        .filter(|(l, _)| l.chars().all(|c| c == 'I' || c == 'Z'))
        .map(|(l, c)| {
            let odd = l
                .chars()
                .enumerate()
                .filter(|&(j, ch)| ch == 'Z' && bits & (1 << (n - 1 - j)) != 0)
                .count()
                % 2;
            c.re * if odd == 0 { 1. } else { -1. }
        })
        .sum()
}

#[test]
fn the_tapered_hamiltonians_keep_the_spectrum_of_their_sector() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for (name, mapping) in [
        ("H2", "jordan_wigner"),
        ("H2", "parity"),
        ("H2", "parity_reduced"),
        ("H2", "bravyi_kitaev"),
        ("LiH", "jordan_wigner"),
        ("LiH", "parity_reduced"),
        ("LiH", "bravyi_kitaev"),
        ("H2O", "jordan_wigner"),
    ] {
        let case = format!("{name} {mapping}");
        let (h, encoding) = molecule(&ctx, name, mapping);
        let n = h.n;
        let reference = encoding.reference();
        let Some(taper) = Taper::find(&ctx, &h, reference).unwrap() else {
            // A two-qubit parity-reduced register has no symmetry left to remove.
            assert!(
                mapping == "parity_reduced" && n <= 2,
                "{case}: no Z2 symmetry beyond the identity"
            );
            println!("{case}: {n} qubits, nothing to taper");
            continue;
        };
        // Every generator commutes with the Hamiltonian terms the search read (`|c|` at or above
        // `TAPER_CUT`): an even number of X or Y factors sit where it has a Z. The terms below
        // the cut that break one are the report's, not the kernel's.
        for &mask in &taper.found {
            let z = label(n, mask);
            for (l, _) in h
                .labels()
                .into_iter()
                .filter(|(_, c)| c.norm() >= TAPER_CUT)
            {
                let anticommuting = l
                    .chars()
                    .zip(z.chars())
                    .filter(|&(p, s)| s == 'Z' && (p == 'X' || p == 'Y'))
                    .count();
                assert_eq!(anticommuting % 2, 0, "{case}: {z} against {l}");
            }
        }
        let tapered = taper.hamiltonian(&ctx, &h).unwrap();
        assert_eq!(tapered.n, n - taper.found.len(), "{case}: width");
        assert_eq!(tapered.n, taper.width(), "{case}: width");
        // The reference determinant is in the sector: both registers give its energy.
        let a = diagonal(&h, reference);
        let b = diagonal(&tapered, taper.bits(reference));
        println!(
            "{case}: {n} -> {} qubits, reference energy {a:+.12} / {b:+.12}",
            tapered.n
        );
        assert!((a - b).abs() <= 1e-10, "{case}: {a} against {b}");
        if n <= 4 {
            let full = lowest(&ctx, &h);
            let e = lowest(&ctx, &tapered);
            println!("{case}: lowest {e:+.12} (untapered {full:+.12})");
            assert!((e - full).abs() <= 1e-10, "{case}: {e} against {full}");
        }
    }
}

#[test]
fn a_leaking_operator_is_refused_and_an_observable_is_projected() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let one = C64::new(1., 0.);
    // ZZ is a symmetry of XX + ZZ; XI anticommutes with it.
    let h = Operator::new(&ctx, 2, &[("XX".into(), one), ("ZZ".into(), one)]).unwrap();
    let taper = Taper::find(&ctx, &h, 0).unwrap().unwrap();
    assert_eq!(taper.width(), 1);
    let leaking = Operator::new(&ctx, 2, &[("XI".into(), one), ("ZZ".into(), one)]).unwrap();
    assert!(taper
        .operator(&ctx, &leaking)
        .unwrap_err()
        .to_string()
        .contains("does not commute"));
    let projected = taper.observable(&ctx, &leaking).unwrap();
    assert_eq!(projected.labels().len(), 1);
    // No symmetry: nothing to taper.
    let x = Operator::new(&ctx, 1, &[("X".into(), one), ("Z".into(), one)]).unwrap();
    assert!(Taper::find(&ctx, &x, 0).unwrap().is_none());
}

/// The lowest eigenvalue of `operator` restricted to the kets `kets` of its register.
fn lowest_on(ctx: &Context, operator: &Operator, kets: &[usize]) -> f64 {
    let basis = Basis::register(ctx, operator.n).unwrap();
    let dense = operator.dense(ctx, &basis).unwrap();
    let size = 1 << operator.n;
    let matrix = nalgebra::DMatrix::from_fn(kets.len(), kets.len(), |a, b| {
        dense.as_slice()[kets[a] * size + kets[b]]
    });
    matrix
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .fold(f64::INFINITY, |m, &e| m.min(e))
}

#[test]
fn a_spatial_generator_survives_integral_noise_through_the_cut_and_its_loss_is_reported() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let n = 4;
    let encoding = Encoding::new("jordan_wigner", n, [1, 1]).unwrap();
    let build = |terms: &[(&str, f64)]| {
        let terms: Vec<(String, C64)> = terms
            .iter()
            .map(|&(label, c)| (label.to_string(), C64::new(c, 0.)))
            .collect();
        Operator::new(&ctx, n, &terms).unwrap()
    };
    // Every off-diagonal string flips all four qubits, so each even-weight Z string commutes with
    // the Hamiltonian: the two number parities (ZZII, IIZZ) and one spatial Z2 (IZIZ, the parity
    // of the second orbital of both spins).
    let clean = [
        ("ZIII", 0.3),
        ("IZII", 0.5),
        ("IIZI", 0.2),
        ("IIIZ", 0.4),
        ("ZZZZ", 0.05),
        ("XXXX", 0.07),
        ("YXXY", -0.05),
    ];
    let mut noisy = clean.to_vec();
    noisy.push(("XIII", 1e-10));
    let mut loud = clean.to_vec();
    loud.push(("XIII", TAPER_CUT));
    let (clean, noisy, loud) = (build(&clean), build(&noisy), build(&loud));
    let reference = encoding.reference();
    // A term at the cut is read: the same strings with the noise raised to the cut lose the alpha
    // parity and the spatial Z2 with it, and nothing is dropped.
    let loud = Taper::find(&ctx, &loud, reference).unwrap().unwrap();
    assert_eq!(loud.generators.len(), 2);
    assert_eq!(loud.report.dropped, 0);
    // With the cut: three generators, and the report names what the tapered Hamiltonian lost.
    let taper = Taper::find(&ctx, &noisy, reference).unwrap().unwrap();
    assert_eq!((taper.generators.len(), taper.width()), (3, 1));
    assert_eq!(taper.report.tolerance, TAPER_CUT);
    assert_eq!(taper.report.dropped, 1);
    assert!(
        (taper.report.norm - 1e-10).abs() < 1e-22,
        "{:?}",
        taper.report
    );
    // The reduced row echelon form folds the alpha parity into the spatial rows; the independent
    // count is one.
    assert_eq!(
        taper.kinds(&encoding).unwrap(),
        [
            GeneratorKind::Spatial,
            GeneratorKind::Spatial,
            GeneratorKind::BetaParity
        ]
    );
    assert_eq!(taper.spatial_count(&encoding).unwrap(), 1);
    // The same Hamiltonian without the noise finds the same generators and drops nothing.
    let quiet = Taper::find(&ctx, &clean, reference).unwrap().unwrap();
    assert_eq!(quiet.generators, taper.generators);
    assert_eq!(quiet.report.dropped, 0);
    assert_eq!(quiet.report.norm, 0.);
    // `operator` checks the full operator and refuses the noise; `hamiltonian` drops it, and only
    // for the Hamiltonian the report was made on.
    assert!(taper
        .operator(&ctx, &noisy)
        .unwrap_err()
        .to_string()
        .contains("does not commute"));
    let tapered = taper.hamiltonian(&ctx, &noisy).unwrap();
    assert_eq!(tapered.n, 1);
    assert!(taper
        .hamiltonian(&ctx, &clean)
        .unwrap_err()
        .to_string()
        .contains("not the Hamiltonian the symmetries were found on"));
    // The tapered ground energy is the lowest of the whole Hamiltonian in the reference's sector
    // (the dropped term leaves the sector, so it has no element there).
    let sector: Vec<usize> = (0..1usize << n)
        .filter(|&ket| taper.in_sector(ket as u64))
        .collect();
    assert_eq!(sector.len(), 2);
    let full = lowest_on(&ctx, &noisy, &sector);
    let reduced = lowest_on(&ctx, &tapered, &[0, 1]);
    assert!(
        (full - reduced).abs() < 1e-12 && (full - reduced).abs() <= taper.report.norm + 1e-12,
        "{full} against {reduced}"
    );
}

#[test]
fn a_noise_norm_above_the_bound_is_refused_by_name() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    // XXIIIIII commutes with every Z string that has equal Z on qubits 0 and 1, so the symmetries
    // are found; the noise strings `X` on qubit 0 with any Z pattern on the other seven qubits
    // (128 distinct strings, each 9e-9, below the cut) break Z0Z1.
    let hamiltonian = |noise: usize| {
        let mut terms: Vec<(String, C64)> = ["XXIIIIII", "ZIIIIIII", "IIZIIIII", "IIIIIZII"]
            .iter()
            .map(|label| (label.to_string(), C64::new(0.4, 0.)))
            .collect();
        for pattern in 0..noise {
            let tail: String = (0..7)
                .map(|b| if pattern >> b & 1 == 1 { 'Z' } else { 'I' })
                .collect();
            terms.push((format!("X{tail}"), C64::new(9e-9, 0.)));
        }
        Operator::new(&ctx, 8, &terms).unwrap()
    };
    // 100 strings: 9e-7, under the bound: tapered, with the loss in the report.
    let accepted = Taper::find(&ctx, &hamiltonian(100), 0).unwrap().unwrap();
    assert_eq!(accepted.report.dropped, 100);
    assert!(accepted.report.norm < TAPER_DROP_BOUND);
    // 128 strings: 1.15e-6, over it.
    let message = Taper::find(&ctx, &hamiltonian(128), 0)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("Z2 symmetry search refused") && message.contains("128 terms"),
        "{message}"
    );
}

/// The lowest eigenvalue of a problem over the kets of its basis that `keep` admits.
fn lowest_over(ctx: &Context, problem: &QuantumProblem, keep: &dyn Fn(u64) -> bool) -> f64 {
    let basis = problem.basis.as_ref().unwrap();
    let d = basis.len();
    let dense = problem.hamiltonian.dense(ctx, basis).unwrap();
    let kept: Vec<usize> = (0..d)
        .filter(|&i| keep(basis.indices.as_slice()[i]))
        .collect();
    let matrix = nalgebra::DMatrix::from_fn(kept.len(), kept.len(), |i, j| {
        dense.as_slice()[kept[i] * d + kept[j]]
    });
    matrix
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .fold(f64::INFINITY, |m, &e| m.min(e))
}

/// SD-10 on the real molecule: aligned HAO water on the 0.20 Angstrom grid (6 active orbitals, 12
/// qubits) keeps its C2v, so its two mirrors give two spatial Z2 beside the two number parities
/// (12 to 8 qubits), and the tapered register's ground energy is the ground energy of the
/// reference's symmetry sector. Measured: the whole number sector reaches -39.9118 Ha and the
/// reference's sector -39.8403 Ha, so in this model the exact ground state lies outside the
/// closed-shell reference's sector, and tapering to that sector excludes it. The gap is not
/// investigated. No term is dropped here; the SD-9 cut is pinned by the coarse-grid test below.
#[test]
fn aligned_c2v_water_tapers_to_8_qubits_and_equals_the_reference_sectors_ground_energy() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (h, encoding) = molecule(&ctx, "H2O", "jordan_wigner");
    let number = QuantumProblem::new(&ctx, encoding, h, true, false, true).unwrap();
    let tapered = number.with_taper().unwrap();
    let taper = tapered.taper.as_ref().unwrap();
    println!(
        "water: {} -> {} qubits, kinds {:?}, spatial {}, report {:?}",
        taper.n,
        tapered.n_qubits(),
        taper.kinds(&tapered.encoding).unwrap(),
        taper.spatial_count(&tapered.encoding).unwrap(),
        taper.report
    );
    assert_eq!(tapered.n_qubits(), 8, "two parities and two mirrors");
    assert_eq!(taper.spatial_count(&tapered.encoding).unwrap(), 2);
    assert_eq!(taper.report.dropped, 0, "{:?}", taper.report);
    assert!(taper.report.norm <= TAPER_DROP_BOUND);
    let whole = lowest_over(&ctx, &number, &|_| true);
    let sector = lowest_over(&ctx, &number, &|bits| taper.in_sector(bits));
    let reduced = lowest_over(&ctx, &tapered, &|_| true);
    println!(
        "water ground energy {whole:+.12} (number sector), {sector:+.12} (its part in the \
         reference's symmetry sector), {reduced:+.12} (tapered)"
    );
    // The tapered ground energy is the lowest of the whole Hamiltonian in the reference's sector,
    // and a sector cannot lie below the number sector that holds it. On this model the number
    // sector's own ground state is in another symmetry sector, 0.0715 Ha below the reference's
    // (-39.9118 against -39.8403 Ha at the first run of the C2v water): the tapered register
    // answers for the reference's sector, as it must, and no longer for the whole number sector.
    assert!(whole <= sector + 1e-12, "{whole} above {sector}");
    assert!(
        (sector - reduced).abs() <= taper.report.norm + 1e-9,
        "{sector} against {reduced}"
    );
}

/// SD-9 on a real molecule, a cut test and not a symmetry test: aligned HAO water on the coarse
/// 0.35 Angstrom grid. It is kept because the closed-shell SCF there breaks both mirrors (SD-10,
/// `molecular/orbital_irreps.rs`), so the Hamiltonian carries integral noise: 788 of its 1707
/// terms lie below the cut and break the one spatial Z2 that survives. The search must read past
/// them (12 to 9 qubits, not the 12 to 10 of the two number parities), say what it dropped, stay
/// under `TAPER_DROP_BOUND`, and keep the ground energy of the number sector (here the ground
/// state is in the reference's sector). This case pins the SD-10 mirror-broken SCF state: if SD-10
/// is ever fixed in the SCF (SY-1.2 symmetrization), the noise this test rests on disappears and
/// the case must be rebuilt, for example as synthetic sub-cut noise, to keep a pin of the cut.
#[test]
fn coarse_water_cut_drops_sub_threshold_terms_and_tapers_to_9_qubits_keeping_its_ground_energy() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (h, encoding) = molecule(&ctx, "H2O_coarse", "jordan_wigner");
    let number = QuantumProblem::new(&ctx, encoding, h, true, false, true).unwrap();
    let tapered = number.with_taper().unwrap();
    let taper = tapered.taper.as_ref().unwrap();
    println!(
        "coarse water: {} -> {} qubits, kinds {:?}, spatial {}, report {:?}",
        taper.n,
        tapered.n_qubits(),
        taper.kinds(&tapered.encoding).unwrap(),
        taper.spatial_count(&tapered.encoding).unwrap(),
        taper.report
    );
    assert!(taper.report.dropped > 0, "{:?}", taper.report);
    assert!(taper.report.norm < TAPER_DROP_BOUND, "{:?}", taper.report);
    assert_eq!(tapered.n_qubits(), 9);
    let whole = lowest_over(&ctx, &number, &|_| true);
    let reduced = lowest_over(&ctx, &tapered, &|_| true);
    println!(
        "coarse water ground energy {whole:+.12} (number sector) against {reduced:+.12} (tapered)"
    );
    assert!(
        (whole - reduced).abs() <= taper.report.norm + 1e-9,
        "{whole} against {reduced}"
    );
}

/// SY-3.3b on the coarse 0.35 Angstrom water: `sector="symmetry"` takes the generators of
/// `taper=True` (the same search, the same cut), drops the same terms and reports them, so its
/// basis is the image of the tapered one and its ground energy is the tapered ground energy. Before
/// the sector adopted the cut it found two generators here (the exact search lost the spatial one
/// to the integral noise) and its sector was the 225-determinant number sector.
#[test]
fn coarse_water_symmetry_sector_finds_the_tapering_generators_and_drops_the_same_noise() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (h, encoding) = molecule(&ctx, "H2O_coarse", "jordan_wigner");
    let (modes, particles) = (encoding.modes, encoding.particles);
    let number = QuantumProblem::new(
        &ctx,
        encoding,
        h.copy_into(&ctx).unwrap(),
        true,
        false,
        true,
    )
    .unwrap();
    let tapered = number.with_taper().unwrap();
    let taper = tapered.taper.as_ref().unwrap();
    let mut sector = QuantumProblem::new_in(
        &ctx,
        Encoding::new("jordan_wigner", modes, particles).unwrap(),
        h,
        Space::Pauli {
            number_conserving: true,
        },
        false,
        true,
    )
    .unwrap();
    sector.attach_register(Register::Symmetry, false).unwrap();
    let record = sector
        .symmetry_sector
        .as_ref()
        .expect("a restricted sector");
    let number_basis = number.basis.as_ref().unwrap();
    let by_loop = number_basis
        .indices
        .as_slice()
        .iter()
        .filter(|&&ket| taper.in_sector(ket))
        .count();
    let dimension = sector.basis.as_ref().unwrap().len();
    println!(
        "coarse water sector: {} generators (taper=True {}), dimension {dimension} of the number \
         sector's {}, tapered basis {}, enumeration {by_loop}, cut {:?}, terms {} -> {}",
        record.labels.z2().len(),
        taper.generators.len(),
        number_basis.len(),
        tapered.basis.as_ref().unwrap().len(),
        record.cut,
        number.hamiltonian.terms.len(),
        sector.hamiltonian.terms.len()
    );
    assert_eq!(record.labels.z2().len(), 3);
    assert_eq!(record.labels.z2(), taper.generators.as_slice());
    assert_eq!(record.number_dimension, number_basis.len());
    assert_eq!(dimension, by_loop);
    assert_eq!(dimension, tapered.basis.as_ref().unwrap().len());
    assert!(dimension < number_basis.len());
    // The one report: the sector's cut is the tapering's, and the Hamiltonian lost exactly those
    // terms.
    assert_eq!(record.cut, Some(taper.report));
    assert!(taper.report.dropped > 0 && taper.report.norm < TAPER_DROP_BOUND);
    assert_eq!(
        number.hamiltonian.terms.len() - sector.hamiltonian.terms.len(),
        taper.report.dropped
    );
    let reduced = lowest_over(&ctx, &tapered, &|_| true);
    let restricted = lowest_over(&ctx, &sector, &|_| true);
    println!("coarse water sector ground {restricted:+.12}, tapered ground {reduced:+.12}");
    assert!(
        (restricted - reduced).abs() <= taper.report.norm + 1e-9,
        "{restricted} against {reduced}"
    );
}

/// SY-3.3b, the refusal on the sector path: the hopping of two classes of orbitals at 9e-9 per
/// Pauli string (each below `TAPER_CUT`, 1024 strings, 1-norm 9.2e-6 above `TAPER_DROP_BOUND`)
/// beside the allowed hopping inside each class. The sector's search refuses by name, and the
/// problem is left as it was.
#[test]
fn a_noise_norm_above_the_bound_is_refused_by_the_symmetry_sector() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let hop = |p: usize, q: usize, others: usize, coefficient: f64| -> Vec<(String, C64)> {
        ['X', 'Y']
            .iter()
            .map(|&letter| {
                let mut spare = 0;
                let label: String = (0..8)
                    .map(|r| {
                        if r == p || r == q {
                            letter
                        } else {
                            spare += 1;
                            if others >> (spare - 1) & 1 == 1 {
                                'Z'
                            } else {
                                'I'
                            }
                        }
                    })
                    .collect();
                (label, C64::new(coefficient, 0.))
            })
            .collect()
    };
    let mut terms: Vec<(String, C64)> = (0..8)
        .map(|r| {
            let label: String = (0..8).map(|j| if j == r { 'Z' } else { 'I' }).collect();
            (label, C64::new(0.3 + 0.1 * r as f64, 0.))
        })
        .collect();
    // The allowed hopping: orbitals 0, 1 and 2, 3 of each spin (qubits 0 to 3 alpha, 4 to 7 beta).
    for (p, q) in [(0, 1), (2, 3), (4, 5), (6, 7)] {
        terms.extend(hop(p, q, 0, 0.1));
    }
    let base = terms.len();
    // The forbidden hopping between the two classes of each spin, dressed with every Z pattern of
    // the other six qubits: number conserving, Hermitian, and it flips the class parity.
    for (p, q) in [
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (4, 6),
        (4, 7),
        (5, 6),
        (5, 7),
    ] {
        for others in 0..64 {
            terms.extend(hop(p, q, others, 9e-9));
        }
    }
    let noise = &terms[base..];
    assert_eq!(noise.len(), 1024);
    assert!(noise.iter().all(|(_, c)| c.re.abs() < TAPER_CUT));
    assert!(noise.iter().map(|(_, c)| c.re.abs()).sum::<f64>() > TAPER_DROP_BOUND);
    let h = Operator::new(&ctx, 8, &terms).unwrap();
    assert_eq!(h.terms.len(), terms.len(), "no two strings merged");
    let mut problem = QuantumProblem::new_in(
        &ctx,
        Encoding::new("jordan_wigner", 8, [2, 2]).unwrap(),
        h,
        Space::Pauli {
            number_conserving: true,
        },
        false,
        true,
    )
    .unwrap();
    let message = problem
        .attach_register(Register::Symmetry, false)
        .unwrap_err()
        .to_string();
    println!("{message}");
    assert!(
        message.contains("Z2 symmetry search refused") && message.contains("1024 terms"),
        "{message}"
    );
    assert!(problem.symmetry_sector.is_none() && problem.basis.is_none());
    assert_eq!(problem.hamiltonian.terms.len(), terms.len());
}
