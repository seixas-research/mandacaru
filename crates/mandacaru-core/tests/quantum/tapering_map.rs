//! SY-3.4 E1: the Pauli-direct tapering map (`Taper::map_term`, `Taper::operator`) against the
//! per-generator Clifford composition `U_j (.) U_j` it replaced. The reference below is that
//! composition, written out with the public algebra only (it is the test's oracle, not a path of
//! the engine): on the H2, LiH and H2O Hamiltonians and on their fermionic, qubit-excitation and
//! coupled-exchange pools, both give the same Pauli strings and coefficients to 2e-15 (relative to
//! the coefficient, at least one). The Hamiltonian is tapered through `Taper::hamiltonian`, which
//! drops the noise terms the tapering report counts (SY-3.3a): the composition runs on the
//! Hamiltonian less those terms.
use mandacaru_algebra::{Basis, Encoding, Operator, Term};
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use mandacaru_quantum::{
    pools,
    tapering::{Taper, TAPER_CUT, TAPER_TOLERANCE},
    QuantumProblem, Space,
};
use nalgebra::DMatrix;

/// `(hamiltonian, encoding)` of H2 (0.74 Angstrom), LiH (1.595 Angstrom, frozen 1s core, the
/// bond orbital pair active) or water (frozen oxygen 1s, 6 active orbitals, 4 + 4 electrons)
/// under `mapping`, from the real-space integrals of the HAO basis, centered on the grid so
/// that the point-group symmetry is exact on it.
fn molecule(ctx: &Context, name: &str, mapping: &str) -> (Operator, Encoding) {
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
            vec![1, 2],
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

/// `(tau_j + X_{q_j}) / sqrt 2`, the Clifford sending the `j`-th generator to the anchor's `X`.
fn clifford(ctx: &Context, taper: &Taper, j: usize) -> Operator {
    let root = std::f64::consts::FRAC_1_SQRT_2;
    Operator::from_terms(
        ctx,
        taper.n,
        vec![
            Term {
                x: 0,
                z: taper.generators[j],
                coefficient: C64::new(root, 0.),
            },
            Term {
                x: 1 << (taper.n - 1 - taper.anchors[j]),
                z: 0,
                coefficient: C64::new(root, 0.),
            },
        ],
    )
    .unwrap()
}

/// The composition `U_k ... U_1 A U_1 ... U_k`, the anchors replaced by their sector signs and
/// deleted, a tapered coefficient below `TAPER_TOLERANCE` dropped.
fn composed(ctx: &Context, taper: &Taper, operator: &Operator) -> Operator {
    let n = taper.n;
    let mut rotated = operator.copy_into(ctx).unwrap();
    for j in 0..taper.anchors.len() {
        let u = clifford(ctx, taper, j);
        rotated = u.compose(ctx, &rotated).unwrap().compose(ctx, &u).unwrap();
    }
    let mut terms = Vec::new();
    for t in rotated
        .terms
        .iter()
        .filter(|t| t.coefficient.norm() > TAPER_TOLERANCE)
    {
        let mut coefficient = t.coefficient;
        for (&q, &sign) in taper.anchors.iter().zip(&taper.signs) {
            let bit = 1u64 << (n - 1 - q);
            match (t.x & bit != 0, t.z & bit != 0) {
                (false, false) => {}
                (true, false) => coefficient *= f64::from(sign),
                _ => panic!("qubit {q} carries Z or Y after the rotation"),
            }
        }
        terms.push(Term {
            x: taper.bits(t.x),
            z: taper.bits(t.z),
            coefficient,
        });
    }
    let out = Operator::from_terms(ctx, taper.width(), terms).unwrap();
    let kept = out
        .terms
        .iter()
        .filter(|t| t.coefficient.norm() > TAPER_TOLERANCE)
        .copied()
        .collect();
    Operator::from_terms(ctx, taper.width(), kept).unwrap()
}

/// `operator` without the terms below `TAPER_CUT` that break a generator, which
/// `Taper::hamiltonian` drops and the tapering report counts (the groups of its decomposition
/// likewise).
fn without_noise(ctx: &Context, taper: &Taper, operator: &Operator) -> Operator {
    let kept = operator
        .terms
        .iter()
        .filter(|t| !(taper.leaks(t.x) && t.coefficient.norm() < TAPER_CUT))
        .copied()
        .collect();
    let mut out = Operator::from_terms(ctx, operator.n, kept).unwrap();
    out.decomposition = operator
        .decomposition
        .iter()
        .map(|group| without_noise(ctx, taper, group))
        .collect();
    out
}

/// The same Pauli strings, with coefficients equal to `SAME` relative to the larger of the
/// coefficient and one (the identity coefficient of water is 22 Ha, whose rounding alone is a few
/// 1e-15 per operation of the composition the engine replaced). The largest difference seen is
/// 1.07e-14, on that 22 Ha term (4.9e-16 relative): the bound is four times that relative error.
/// LiH's largest, 1.33e-15, is absolute (the scale is 1 where it occurs): the bound sits 1.5
/// times above it, the thinnest margin of the three molecules.
const SAME: f64 = 2e-15;

fn scale(c: C64) -> f64 {
    c.norm().max(1.)
}

/// The same Pauli strings, with coefficients equal to `SAME` relative to their size.
fn same(case: &str, a: &Operator, b: &Operator) -> f64 {
    assert_eq!(a.n, b.n, "{case}: width");
    assert_eq!(a.terms.len(), b.terms.len(), "{case}: number of terms");
    let mut worst: f64 = 0.;
    for (s, t) in a.terms.iter().zip(&b.terms) {
        assert_eq!((s.x, s.z), (t.x, t.z), "{case}: Pauli strings");
        let difference = (s.coefficient - t.coefficient).norm();
        assert!(
            difference <= SAME * scale(s.coefficient),
            "{case}: {s:?} against {t:?}"
        );
        worst = worst.max(difference);
    }
    worst
}

#[test]
fn the_pauli_direct_map_equals_the_clifford_composition() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for (name, mapping) in [
        ("H2", "jordan_wigner"),
        ("H2", "parity"),
        ("H2", "bravyi_kitaev"),
        ("LiH", "jordan_wigner"),
        ("LiH", "parity"),
        ("H2O", "jordan_wigner"),
        ("H2O", "bravyi_kitaev"),
    ] {
        let case = format!("{name} {mapping}");
        let (h, encoding) = molecule(&ctx, name, mapping);
        let taper = Taper::find(&ctx, &h, encoding.reference())
            .unwrap()
            .expect(&case);
        // The Hamiltonian, as a whole and term by term (a symmetric term maps, a leaking one
        // does not). The reference composition runs on the Hamiltonian less the noise terms the
        // report counts: a leaking term has no image.
        let whole = taper.hamiltonian(&ctx, &h).unwrap();
        let clean = without_noise(&ctx, &taper, &h);
        let mut worst = same(&case, &whole, &composed(&ctx, &taper, &clean));
        // The groups of a molecular Hamiltonian's decomposition (the one-body and the two-body
        // terms) taper like the Hamiltonian, and none leaks.
        assert_eq!(whole.decomposition.len(), h.decomposition.len(), "{case}");
        for (group, source) in whole.decomposition.iter().zip(&clean.decomposition) {
            worst = worst.max(same(
                &format!("{case} group"),
                group,
                &composed(&ctx, &taper, source),
            ));
        }
        for t in h
            .terms
            .iter()
            .filter(|t| t.coefficient.norm() > TAPER_TOLERANCE)
        {
            let single = Operator::from_terms(&ctx, h.n, vec![*t]).unwrap();
            let mapped = taper.map_term(t).unwrap();
            assert_eq!(mapped.is_some(), !taper.leaks(t.x), "{case}: {t:?}");
            if let Some(mapped) = mapped {
                let reference = composed(&ctx, &taper, &single);
                assert_eq!(reference.terms.len(), 1, "{case}: {t:?}");
                let r = reference.terms[0];
                assert_eq!((mapped.x, mapped.z), (r.x, r.z), "{case}: {t:?}");
                assert!((mapped.coefficient - r.coefficient).norm() <= SAME * scale(r.coefficient));
            }
        }
        // The pools: every generator that commutes with the symmetries.
        let mut generators = 0;
        for pool_name in ["fermionic", "qeb", "ceo"] {
            let pool = pools::build(&ctx, &encoding, pool_name, true).unwrap();
            for generator in pool
                .operators
                .iter()
                .filter(|g| g.operator.terms.iter().all(|t| !taper.leaks(t.x)))
            {
                let tapered = taper.operator(&ctx, &generator.operator).unwrap();
                let reference = composed(&ctx, &taper, &generator.operator);
                worst = worst.max(same(
                    &format!("{case} {pool_name} {}", generator.label),
                    &tapered,
                    &reference,
                ));
                generators += 1;
            }
        }
        println!(
            "{case}: {} -> {} qubits, {} terms -> {}, {} decomposition groups, {generators} \
             pool generators, largest difference {worst:.2e}",
            h.n,
            whole.n,
            h.terms.len(),
            whole.terms.len(),
            whole.decomposition.len()
        );
    }
}

#[test]
fn a_decomposition_is_carried_into_the_tapered_register() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let one = C64::new(1., 0.);
    let half = C64::new(0.5, 0.);
    // XX and ZZ commute with ZZ; the two groups are the decomposition.
    let mut h = Operator::new(&ctx, 2, &[("XX".into(), half), ("ZZ".into(), one)]).unwrap();
    h.decomposition
        .push(Operator::new(&ctx, 2, &[("XX".into(), half)]).unwrap());
    h.decomposition
        .push(Operator::new(&ctx, 2, &[("ZZ".into(), one)]).unwrap());
    let taper = Taper::find(&ctx, &h, 0).unwrap().unwrap();
    // XI anticommutes with ZZ: no image on the tapered register.
    let leaking = Term {
        x: 0b10,
        z: 0,
        coefficient: one,
    };
    assert!(taper.map_term(&leaking).unwrap().is_none());
    let tapered = taper.operator(&ctx, &h).unwrap();
    assert_eq!(tapered.n, 1);
    assert_eq!(tapered.decomposition.len(), 2);
    for group in &tapered.decomposition {
        assert_eq!(group.n, 1);
    }
    // The groups add up to the tapered Hamiltonian.
    let sum = tapered.decomposition[0]
        .add(&ctx, &tapered.decomposition[1], one)
        .unwrap();
    same("decomposition", &sum, &tapered);
}

/// The standard matrix of a Pauli label (qubit zero the most significant factor), by Kronecker
/// products of the 2 x 2 matrices: it uses nothing of the engine's algebra.
fn pauli_matrix(label: &str) -> DMatrix<C64> {
    let (zero, one, i) = (C64::new(0., 0.), C64::new(1., 0.), C64::new(0., 1.));
    let mut out = DMatrix::from_element(1, 1, one);
    for letter in label.chars() {
        let factor = match letter {
            'I' => DMatrix::from_row_slice(2, 2, &[one, zero, zero, one]),
            'X' => DMatrix::from_row_slice(2, 2, &[zero, one, one, zero]),
            'Y' => DMatrix::from_row_slice(2, 2, &[zero, -i, i, zero]),
            _ => DMatrix::from_row_slice(2, 2, &[one, zero, zero, -one]),
        };
        out = out.kronecker(&factor);
    }
    out
}

/// The matrix of `operator` as the sum of its coefficients times standard Pauli matrices, checked
/// against the engine's own dense matrix of it.
fn matrix_of(ctx: &Context, operator: &Operator) -> DMatrix<C64> {
    let size = 1 << operator.n;
    let mut out = DMatrix::from_element(size, size, C64::new(0., 0.));
    for (label, c) in operator.labels() {
        out += pauli_matrix(&label) * c;
    }
    let basis = Basis::register(ctx, operator.n).unwrap();
    let dense = operator.dense(ctx, &basis).unwrap();
    let engine = DMatrix::from_fn(size, size, |i, j| dense.as_slice()[i * size + j]);
    assert!((&out - engine).norm() < 1e-13, "the label convention");
    out
}

/// What tapering must give, by explicit matrix products: `M = U_k ... U_1 A U_1 ... U_k` with
/// `U_j = (tau_j + X_{q_j}) / sqrt 2` as a matrix, then `V^dagger M V` on the sector of the
/// reference (every anchor in the `X` eigenstate of its sign, the other qubits free). `M` must
/// not leave the sector.
fn tapered_by_matrices(taper: &Taper, a: &DMatrix<C64>) -> DMatrix<C64> {
    let n = taper.n;
    let root = std::f64::consts::FRAC_1_SQRT_2;
    let mut m = a.clone();
    for (&tau, &q) in taper.generators.iter().zip(&taper.anchors) {
        let tau_label: String = (0..n)
            .map(|k| {
                if tau & (1 << (n - 1 - k)) != 0 {
                    'Z'
                } else {
                    'I'
                }
            })
            .collect();
        let x_label: String = (0..n).map(|k| if k == q { 'X' } else { 'I' }).collect();
        let u = (pauli_matrix(&tau_label) + pauli_matrix(&x_label)) * C64::new(root, 0.);
        assert!((&u * &u - DMatrix::identity(1 << n, 1 << n)).norm() < 1e-13);
        m = &u * m * &u;
    }
    let kept: Vec<usize> = (0..n).filter(|q| !taper.anchors.contains(q)).collect();
    let (full, tapered) = (1usize << n, 1usize << kept.len());
    let mut v = DMatrix::from_element(full, tapered, C64::new(0., 0.));
    for t in 0..tapered {
        for index in 0..full {
            let bit = |q: usize| index >> (n - 1 - q) & 1;
            let on_kept = kept
                .iter()
                .enumerate()
                .all(|(at, &q)| bit(q) == t >> (kept.len() - 1 - at) & 1);
            if !on_kept {
                continue;
            }
            let mut amplitude = root.powi(taper.anchors.len() as i32);
            for (&q, &sign) in taper.anchors.iter().zip(&taper.signs) {
                if bit(q) == 1 {
                    amplitude *= f64::from(sign);
                }
            }
            v[(index, t)] = C64::new(amplitude, 0.);
        }
    }
    let inside = &m * &v;
    let block = v.adjoint() * &inside;
    assert!(
        (&inside - &v * &block).norm() < 1e-12,
        "the conjugated operator leaves the sector"
    );
    block
}

#[test]
fn the_tapered_operators_equal_the_dense_conjugation_restricted_to_the_sector() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let n = 4;
    let encoding = Encoding::new("jordan_wigner", n, [1, 1]).unwrap();
    let build = |terms: &[(&str, f64)]| {
        let terms: Vec<(String, C64)> = terms
            .iter()
            .map(|&(label, c)| (label.to_string(), C64::new(c, 0.)))
            .collect();
        Operator::new(&ctx, n, &terms).unwrap()
    };
    // Spin-block hops with Y letters and cross-block strings: Z0Z1 and Z2Z3 commute with all.
    let diagonal = [("ZIII", 0.3), ("IZII", 0.5), ("IIZI", 0.2), ("IIIZ", 0.4)];
    let rest = [
        ("XXII", 0.2),
        ("YYII", 0.2),
        ("XYII", 0.15),
        ("YXII", -0.15),
        ("IIXX", 0.25),
        ("IIYY", 0.25),
        ("XXXX", 0.07),
        ("YXXY", -0.05),
        ("ZIXX", 0.04),
        ("IZYY", 0.06),
    ];
    let all: Vec<(&str, f64)> = diagonal.iter().chain(&rest).copied().collect();
    let mut h = build(&all);
    h.decomposition.push(build(&diagonal));
    h.decomposition.push(build(&rest));
    // |1010>: the reference of one alpha and one beta electron, so both signs are -1.
    let taper = Taper::find(&ctx, &h, encoding.reference())
        .unwrap()
        .unwrap();
    assert_eq!(taper.generators.len(), 2);
    assert_eq!(taper.signs, vec![-1, -1]);
    let tapered = taper.operator(&ctx, &h).unwrap();
    let mut checked = 0;
    let mut compare = |name: &str, source: &Operator, engine: &Operator| {
        let expected = tapered_by_matrices(&taper, &matrix_of(&ctx, source));
        let difference = (expected - matrix_of(&ctx, engine)).norm();
        assert!(difference < 1e-12, "{name}: {difference:.2e}");
        checked += 1;
    };
    compare("the Hamiltonian", &h, &tapered);
    compare(
        "the diagonal group",
        &h.decomposition[0],
        &tapered.decomposition[0],
    );
    compare(
        "the hop group",
        &h.decomposition[1],
        &tapered.decomposition[1],
    );
    // The fermionic pool: every generator that commutes with the symmetries (anti-Hermitian, with
    // imaginary coefficients).
    let pool = pools::build(&ctx, &encoding, "fermionic", true).unwrap();
    let mut generators = 0;
    for generator in pool
        .operators
        .iter()
        .filter(|g| g.operator.terms.iter().all(|t| !taper.leaks(t.x)))
    {
        let engine = taper.operator(&ctx, &generator.operator).unwrap();
        compare(&generator.label, &generator.operator, &engine);
        generators += 1;
    }
    assert!(generators > 0);
    println!("dense conjugation: {checked} operators on {n} qubits, {generators} pool generators");
}

#[test]
fn a_decomposition_group_that_leaks_refuses_the_taper_and_leaves_the_problem_alone() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let n = 4;
    let build = |terms: &[(&str, f64)]| {
        let terms: Vec<(String, C64)> = terms
            .iter()
            .map(|&(label, c)| (label.to_string(), C64::new(c, 0.)))
            .collect();
        Operator::new(&ctx, n, &terms).unwrap()
    };
    let symmetric = [
        ("ZIII", 0.3),
        ("IZII", 0.5),
        ("IIZI", 0.2),
        ("IIIZ", 0.4),
        ("XXII", 0.2),
        ("YYII", 0.2),
        ("IIXX", 0.25),
        ("IIYY", 0.25),
    ];
    // The Hamiltonian is symmetric (the `XIII` of the two groups cancels in it), the groups are not.
    let mut leaking: Vec<(&str, f64)> = symmetric.to_vec();
    leaking.push(("XIII", 0.4));
    let mut h = build(&symmetric);
    h.decomposition.push(build(&leaking));
    h.decomposition.push(build(&[("XIII", -0.4)]));
    let mut problem = QuantumProblem::new_in(
        &ctx,
        Encoding::new("jordan_wigner", n, [1, 1]).unwrap(),
        h,
        Space::Pauli {
            number_conserving: false,
        },
        false,
        true,
    )
    .unwrap();
    let hamiltonian = problem.hamiltonian.labels();
    let pool: Vec<String> = problem.pool.iter().map(|g| g.label.clone()).collect();
    let message = problem.taper().unwrap_err().to_string();
    assert!(
        message.contains("group 0")
            && message.contains("XIII")
            && message.contains("does not commute"),
        "{message}"
    );
    assert!(problem.taper.is_none());
    assert_eq!(problem.n_qubits(), n);
    assert_eq!(problem.hamiltonian.labels(), hamiltonian);
    assert_eq!(problem.hamiltonian.decomposition.len(), 2);
    let after: Vec<String> = problem.pool.iter().map(|g| g.label.clone()).collect();
    assert_eq!(after, pool);
}
