use mandacaru_algebra::{CrystalPointSymmetry, Encoding, Operator};
use mandacaru_math::{Context, Error, C64};
use mandacaru_quantum::{pools, QuantumProblem, Register, SolveOptions, Space};

#[test]
fn every_pool_is_antihermitian_and_conserving_pools_stay_in_the_physical_sector() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    for mapping in ["jordan_wigner", "parity", "bravyi_kitaev", "parity_reduced"] {
        let encoding = Encoding::new(mapping, 6, [1, 1]).unwrap();
        for name in ["fermionic", "singlet", "qeb", "ceo", "ceo-ovp"] {
            let pool = pools::build(&ctx, &encoding, name, true).unwrap();
            let basis = mandacaru_algebra::Basis::new(&ctx, &encoding, true).unwrap();
            assert!(pool.screenable.iter().any(|v| *v));
            for generator in pool.operators {
                basis.check_invariant(&generator.operator).unwrap();
                let sum = generator
                    .operator
                    .add(
                        &ctx,
                        &generator.operator.dagger(&ctx).unwrap(),
                        C64::new(1., 0.),
                    )
                    .unwrap();
                assert!(sum.terms.is_empty());
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn qubit_generators_require_an_untapered_full_register() {
    let ctx = Context::new(Some(1), 16 << 20).unwrap();
    let encoding = Encoding::new("jordan_wigner", 6, [1, 1]).unwrap();
    let pool = pools::build::<f64>(&ctx, &encoding, "qubit", true).unwrap();
    let basis = mandacaru_algebra::Basis::new(&ctx, &encoding, true).unwrap();
    assert!(pool
        .operators
        .iter()
        .any(|g| basis.check_invariant(&g.operator).is_err()));
    let reduced = Encoding::new("parity_reduced", 4, [1, 1]).unwrap();
    assert!(pools::build::<f64>(&ctx, &reduced, "qubit", true).is_err());
}

#[test]
fn spin_orbit_rotations_conserve_total_number_and_include_complex_spin_flips() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    for mapping in ["jordan_wigner", "parity", "bravyi_kitaev"] {
        let encoding = Encoding::new(mapping, 4, [1, 1]).unwrap();
        let pool = pools::build(&ctx, &encoding, "spin-orbit", true).unwrap();
        assert_eq!(pool.operators.len(), 10);
        // Generalized over the four slots: six pairs of singles and the three pairings of the one
        // quadruple, each a real and an imaginary generator.
        let generalized =
            pools::build::<f64>(&ctx, &encoding, "spin-orbit-generalized", true).unwrap();
        assert_eq!(generalized.operators.len(), 2 * 6 + 2 * 3);
        assert!(generalized
            .operators
            .iter()
            .all(|g| g.operator.is_antihermitian()));
        let mut number = Operator::new(&ctx, 4, &[]).unwrap();
        for p in 0..4 {
            number = number
                .add(
                    &ctx,
                    &encoding.monomial(&ctx, &[(p, true), (p, false)]).unwrap(),
                    C64::new(1., 0.),
                )
                .unwrap();
        }
        let sector = mandacaru_algebra::Basis::new(&ctx, &encoding, true).unwrap();
        assert!(pool
            .operators
            .iter()
            .any(|g| sector.check_invariant(&g.operator).is_err()));
        for g in &pool.operators {
            assert!(g.operator.is_antihermitian());
            let left = g.operator.compose(&ctx, &number).unwrap();
            let right = number.compose(&ctx, &g.operator).unwrap();
            assert!(left
                .add(&ctx, &right, C64::new(-1., 0.))
                .unwrap()
                .terms
                .is_empty());
        }
        assert!(pool.operators.iter().any(|g| g.label == "iS(0->3)"));
        assert_eq!(
            pools::build::<f64>(&ctx, &encoding, "spin-orbit", false)
                .unwrap()
                .operators
                .len(),
            2
        );
    }
    let reduced = Encoding::new("parity_reduced", 4, [1, 1]).unwrap();
    assert!(pools::build::<f64>(&ctx, &reduced, "spin-orbit", true).is_err());
    drop(reduced);
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn complex_spin_mixing_reaches_the_independent_one_electron_ground_state() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    for mapping in ["jordan_wigner", "parity", "bravyi_kitaev"] {
        let encoding = Encoding::new(mapping, 4, [1, 0]).unwrap();
        let mut h = Operator::new(&ctx, 4, &[]).unwrap();
        for (p, e) in [-0.7, 0.8, 0.3, 0.9].into_iter().enumerate() {
            h = h
                .add(
                    &ctx,
                    &encoding.monomial(&ctx, &[(p, true), (p, false)]).unwrap(),
                    C64::new(e, 0.),
                )
                .unwrap();
        }
        for (p, q, c) in [(2, 0, C64::new(0., 0.2)), (0, 2, C64::new(0., -0.2))] {
            h = h
                .add(
                    &ctx,
                    &encoding.monomial(&ctx, &[(p, true), (q, false)]).unwrap(),
                    c,
                )
                .unwrap();
        }
        let mut p = QuantumProblem::new(&ctx, encoding, h, false, false, true).unwrap();
        p.use_pool("spin-orbit", true).unwrap();
        let result = p
            .solve(
                &SolveOptions {
                    adapt: true,
                    max_growth: 8,
                    gradient_tolerance: Some(1e-9),
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        assert!(result.success, "{mapping}: {}", result.message);
        assert!((result.energy - (-0.2 - 0.29_f64.sqrt())).abs() < 1e-11);
        assert!(result.labels.iter().any(|l| l.starts_with("iS")));
        let mut beta = 0.;
        for (&encoded, amplitude) in p
            .register("test")
            .unwrap()
            .indices
            .as_slice()
            .iter()
            .zip(result.state.as_slice())
        {
            let occupation = p.encoding.decode(encoded);
            if occupation.count_ones() != 1 {
                assert!(amplitude.norm() < 1e-12);
            }
            beta += (occupation & 3).count_ones() as f64 * amplitude.norm_sqr();
        }
        assert!(beta > 0.01);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn adaptive_exchange_pools_solve_a_rotated_two_site_ground_state() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    for name in ["fermionic", "qeb", "ceo", "ceo-ovp"] {
        let encoding = Encoding::new("jordan_wigner", 4, [1, 1]).unwrap();
        let one = [[-0.7, -0.2], [-0.2, 0.4]];
        let mut terms = vec![];
        for spin in 0..2 {
            for (i, row) in one.iter().enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    terms.push((
                        vec![(2 * spin + i, true), (2 * spin + j, false)],
                        C64::new(value, 0.),
                    ));
                }
            }
        }
        let mut h = Operator::new(&ctx, encoding.n_qubits(), &[]).unwrap();
        for (ladders, coefficient) in terms {
            h = h
                .add(
                    &ctx,
                    &encoding.monomial(&ctx, &ladders).unwrap(),
                    coefficient,
                )
                .unwrap();
        }
        let mut problem = QuantumProblem::new(&ctx, encoding, h, true, false, true).unwrap();
        problem.use_pool(name, true).unwrap();
        let result = problem
            .solve(
                &SolveOptions {
                    adapt: true,
                    max_growth: 8,
                    gradient_tolerance: Some(1e-8),
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        let exact = -0.3 - (1.21_f64 + 0.16).sqrt();
        assert!(result.success, "{name}: {}", result.message);
        assert!(
            (result.energy - exact).abs() < 1e-9,
            "{name}: {} vs {exact}",
            result.energy
        );
    }
}

#[test]
fn coupled_exchange_growth_expands_live_members_with_independent_parameters() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let encoding = Encoding::new("jordan_wigner", 4, [1, 1]).unwrap();
    let mut h = Operator::new(&ctx, 4, &[]).unwrap();
    for spin in 0..2 {
        for (i, j) in [(2 * spin, 2 * spin + 1), (2 * spin + 1, 2 * spin)] {
            h = h
                .add(
                    &ctx,
                    &encoding.monomial(&ctx, &[(i, true), (j, false)]).unwrap(),
                    C64::new(-0.8, 0.),
                )
                .unwrap();
        }
    }
    for site in 0..2 {
        h = h
            .add(
                &ctx,
                &encoding
                    .monomial(
                        &ctx,
                        &[
                            (site, true),
                            (site, false),
                            (site + 2, true),
                            (site + 2, false),
                        ],
                    )
                    .unwrap(),
                C64::new(3., 0.),
            )
            .unwrap();
    }
    let mut problem = QuantumProblem::new(&ctx, encoding, h, true, false, true).unwrap();
    problem.use_pool("ceo", true).unwrap();
    // The inner optimizer stops at 1e-6, not at roundoff: on this symmetric dimer the member
    // gradients of the coupled step are zero up to the roundoff left in the parameters of the
    // earlier steps, and the live-member threshold (1e-12) must not decide which operators are
    // taken. (At the default tolerance the carried curvature of BFGS leaves them below it and the
    // combined operator is taken whole, with the same energy.)
    let mut options = SolveOptions {
        adapt: true,
        max_growth: 12,
        gradient_tolerance: Some(1e-8),
        ..Default::default()
    };
    options.optimizer.tolerance = Some(1e-6);
    let result = problem.solve(&options, None).unwrap();
    assert!(result.success, "{}", result.message);
    assert!((result.energy - (3. - (9. + 16. * 0.8_f64.powi(2)).sqrt()) / 2.).abs() < 1e-9);
    assert!(result.indices.iter().any(|&i| !problem.pool_screenable[i]));
    assert!(result.parameters.len() > result.iterations.len());
}

#[test]
fn every_pool_that_builds_has_a_kind_and_an_unknown_name_has_neither() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let encoding = Encoding::new("jordan_wigner", 6, [1, 1]).unwrap();
    let mut labels = std::collections::BTreeSet::new();
    for name in [
        "fermionic",
        "singlet",
        "spin-orbit",
        "qubit",
        "qeb",
        "ceo",
        "ceo-ovp",
    ] {
        pools::build::<f64>(&ctx, &encoding, name, true).unwrap();
        assert!(labels.insert(pools::kind(name).unwrap()), "{name}");
        assert!(!pools::citations(name).unwrap().is_empty(), "{name}");
    }
    assert!(pools::kind("uccsd").is_err());
    assert!(pools::citations("uccsd").is_err());
    // The one list of names: every one builds, and only the singlet pool is state-vector only.
    let names = pools::names();
    assert!(names.contains(&"singlet") && names.len() >= labels.len());
    for name in &names {
        pools::build::<f64>(&ctx, &encoding, name, true).unwrap();
        let circuits = pools::runs_on_circuits(name).unwrap();
        assert_eq!(circuits, *name != "singlet", "{name}");
        // The table's flags, read by capability: the spin-orbit pools, and the one pool whose
        // generators change the particle number (which, with the spin-orbit pools, is register-based).
        let flags = pools::capabilities(name).unwrap();
        assert_eq!(flags.circuits, circuits, "{name}");
        assert_eq!(flags.excited, *name != "singlet", "{name}");
        assert_eq!(flags.spin_orbit, name.starts_with("spin-orbit"), "{name}");
        assert_eq!(flags.spin_orbit, pools::is_spin_orbit(name), "{name}");
        assert_eq!(flags.conserves_number, *name != "qubit", "{name}");
        assert_eq!(
            flags.conserves_number,
            pools::conserves_number(name),
            "{name}"
        );
        assert_eq!(
            pools::needs_untapered_register(name),
            flags.spin_orbit || !flags.conserves_number,
            "{name}"
        );
    }
    assert!(pools::runs_on_circuits("uccsd").is_err());
    // An unknown name fails closed: it is no spin-orbit pool, conserves nothing and needs the
    // untapered register.
    assert!(pools::capabilities("uccsd").is_err());
    assert!(!pools::is_spin_orbit("uccsd") && !pools::conserves_number("uccsd"));
    assert!(pools::needs_untapered_register("uccsd"));
    assert!(pools::build::<f64>(&ctx, &encoding, "uccsd", true).is_err());
    assert_eq!(ctx.memory_used(), 0);
}

/// `Sz` and `S^2 = S- S+ + Sz (Sz + 1)` of the spatial orbitals of `encoding`, as qubit operators
/// (alpha slots first, as the encoding orders them).
fn spin_operators(ctx: &Context, encoding: &Encoding) -> (Operator, Operator) {
    let m = encoding.modes / 2;
    let n = encoding.n_qubits();
    let mut sz = Operator::new(ctx, n, &[]).unwrap();
    let mut raise = Operator::new(ctx, n, &[]).unwrap();
    for p in 0..m {
        for (slot, sign) in [(p, 0.5), (m + p, -0.5)] {
            let number = encoding
                .monomial(ctx, &[(slot, true), (slot, false)])
                .unwrap();
            sz = sz.add(ctx, &number, C64::new(sign, 0.)).unwrap();
        }
        let flip = encoding
            .monomial(ctx, &[(p, true), (m + p, false)])
            .unwrap();
        raise = raise.add(ctx, &flip, C64::new(1., 0.)).unwrap();
    }
    let lower = raise.dagger(ctx).unwrap();
    let s2 = lower
        .compose(ctx, &raise)
        .unwrap()
        .add(ctx, &sz.compose(ctx, &sz).unwrap(), C64::new(1., 0.))
        .unwrap()
        .add(ctx, &sz, C64::new(1., 0.))
        .unwrap();
    (sz, s2)
}

/// The largest coefficient of `[a, b]`.
fn commutator_norm(ctx: &Context, a: &Operator, b: &Operator) -> f64 {
    a.commutator(ctx, b)
        .unwrap()
        .terms
        .iter()
        .map(|t| t.coefficient.norm())
        .fold(0., f64::max)
}

#[test]
fn every_singlet_generator_commutes_with_spin_and_number_and_the_pool_has_the_singlet_count() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    for mapping in ["jordan_wigner", "parity", "bravyi_kitaev"] {
        // Four spatial orbitals, two electrons in each spin: two occupied, two empty.
        let encoding = Encoding::new(mapping, 8, [2, 2]).unwrap();
        let (sz, s2) = spin_operators(&ctx, &encoding);
        let mut number = Operator::new(&ctx, 8, &[]).unwrap();
        for p in 0..8 {
            let one = encoding.monomial(&ctx, &[(p, true), (p, false)]).unwrap();
            number = number.add(&ctx, &one, C64::new(1., 0.)).unwrap();
        }
        // The operator is the right one: the closed-shell reference has S^2 = 0, a high-spin
        // pair of alpha electrons S^2 = 2 and an alpha and a beta electron in two orbitals 1.
        let occupation = |slots: &[usize]| {
            encoding.encode(slots.iter().fold(0u64, |out, &j| out | 1u64 << (7 - j)))
        };
        assert!(s2.expectation_at(encoding.reference()).norm() < 1e-12);
        assert!((s2.expectation_at(occupation(&[0, 1])).re - 2.).abs() < 1e-12);
        assert!((s2.expectation_at(occupation(&[0, 5])).re - 1.).abs() < 1e-12);

        let pool = pools::build(&ctx, &encoding, "singlet", true).unwrap();
        // Four singles, and the ten pairs of them (the dimension of the singlet doubles).
        assert_eq!(pool.operators.len(), 4 + 10, "{mapping}");
        assert!(pool.screenable.iter().all(|v| *v));
        let labels: std::collections::BTreeSet<_> =
            pool.operators.iter().map(|g| g.label.clone()).collect();
        assert_eq!(labels.len(), pool.operators.len(), "{mapping}");
        let mut worst: f64 = 0.;
        let mut noncommuting = Vec::new();
        for generator in &pool.operators {
            assert!(generator.operator.is_antihermitian(), "{}", generator.label);
            assert!(!generator.operator.terms.is_empty(), "{}", generator.label);
            for conserved in [&s2, &sz, &number] {
                worst = worst.max(commutator_norm(&ctx, &generator.operator, conserved));
            }
            // The test of a circuit: `execution.rs` refuses a generator with two terms that
            // anticommute, because its exponential is then no product of Pauli rotations.
            let terms = &generator.operator.terms;
            if terms.iter().any(|first| {
                terms.iter().any(|second| {
                    ((first.x & second.z).count_ones() + (first.z & second.x).count_ones()) % 2 != 0
                })
            }) {
                noncommuting.push(generator.label.as_str());
            }
        }
        println!(
            "{mapping}: {} generators, worst [G, S^2/Sz/N] = {worst:.2e}; {} with noncommuting terms: {noncommuting:?}",
            pool.operators.len(),
            noncommuting.len()
        );
        assert!(worst < 1e-12, "{mapping}: {worst}");
        if mapping == "jordan_wigner" {
            // The alpha and beta halves of a single sit on disjoint qubits.
            assert!(noncommuting.iter().all(|label| label.starts_with("SD")));
        }
        // Without singles only the doubles remain.
        let doubles = pools::build::<f64>(&ctx, &encoding, "singlet", false).unwrap();
        assert_eq!(doubles.operators.len(), 10);

        // The check can fail: a spin-orbital excitation of one spin changes S^2.
        let spin_orbital = pools::build(&ctx, &encoding, "fermionic", true).unwrap();
        assert!(spin_orbital
            .operators
            .iter()
            .any(|g| commutator_norm(&ctx, &g.operator, &s2) > 1e-3));
    }
}

/// Three sites with spin-independent hopping `hopping`, an on-site repulsion `repulsion` and a
/// pair hop `pair_hop` of both electrons of the first site to the second and back: two electrons,
/// the closed-shell reference on the first orbital, and a Hamiltonian that commutes with S^2.
fn three_site_problem(
    ctx: &Context,
    hopping: [[f64; 3]; 3],
    repulsion: [f64; 3],
    pair_hop: f64,
    pool: &str,
) -> QuantumProblem {
    three_site_in(ctx, hopping, repulsion, pair_hop, Space::Sector, pool)
}

/// [`three_site_problem`] in the given space.
fn three_site_in(
    ctx: &Context,
    hopping: [[f64; 3]; 3],
    repulsion: [f64; 3],
    pair_hop: f64,
    space: Space,
    pool: &str,
) -> QuantumProblem {
    let encoding = Encoding::new("jordan_wigner", 6, [1, 1]).unwrap();
    let mut h = Operator::new(ctx, 6, &[]).unwrap();
    for spin in 0..2 {
        for (p, row) in hopping.iter().enumerate() {
            for (q, &value) in row.iter().enumerate() {
                if value != 0. {
                    let hop = encoding
                        .monomial(ctx, &[(3 * spin + p, true), (3 * spin + q, false)])
                        .unwrap();
                    h = h.add(ctx, &hop, C64::new(value, 0.)).unwrap();
                }
            }
        }
    }
    for (p, &u) in repulsion.iter().enumerate() {
        let both = encoding
            .monomial(ctx, &[(p, true), (p, false), (p + 3, true), (p + 3, false)])
            .unwrap();
        h = h.add(ctx, &both, C64::new(u, 0.)).unwrap();
    }
    if pair_hop != 0. {
        for ladders in [
            [(1, true), (4, true), (3, false), (0, false)],
            [(0, true), (3, true), (4, false), (1, false)],
        ] {
            let hop = encoding.monomial(ctx, &ladders).unwrap();
            h = h.add(ctx, &hop, C64::new(pair_hop, 0.)).unwrap();
        }
    }
    let mut problem = QuantumProblem::new_in(ctx, encoding, h, space, false, true).unwrap();
    problem.use_pool(pool, true).unwrap();
    problem
}

const TRIMER: [[f64; 3]; 3] = [[-0.9, -0.3, 0.1], [-0.3, 0.2, -0.25], [0.1, -0.25, 0.6]];
const REPULSION: [f64; 3] = [1.2, 0.8, 0.5];

fn adaptive() -> SolveOptions {
    SolveOptions {
        adapt: true,
        max_growth: 12,
        gradient_tolerance: Some(1e-8),
        ..Default::default()
    }
}

#[test]
fn adapt_with_the_singlet_pool_matches_the_spin_orbital_energy_with_fewer_parameters_and_no_spin() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let spin_orbital = three_site_problem(&ctx, TRIMER, REPULSION, 0., "fermionic");
    let singlet = three_site_problem(&ctx, TRIMER, REPULSION, 0., "singlet");
    assert_eq!(singlet.pool.len(), 2 + 3);
    let by_spin_orbital = spin_orbital.solve(&adaptive(), None).unwrap();
    let by_singlet = singlet.solve(&adaptive(), None).unwrap();
    let reference = by_singlet.reference;
    assert!(by_spin_orbital.success, "{}", by_spin_orbital.message);
    assert!(by_singlet.success, "{}", by_singlet.message);
    println!(
        "reference {reference:.10}; spin-orbital pool {} operators: {} parameters, E = {:.12}; \
         singlet pool {} operators: {} parameters, E = {:.12}; labels {:?}",
        spin_orbital.pool.len(),
        by_spin_orbital.parameters.len(),
        by_spin_orbital.energy,
        singlet.pool.len(),
        by_singlet.parameters.len(),
        by_singlet.energy,
        by_singlet.labels,
    );
    assert!(by_singlet.energy < reference - 1e-3);
    assert!(
        (by_singlet.energy - by_spin_orbital.energy).abs() < 1e-8,
        "{} vs {}",
        by_singlet.energy,
        by_spin_orbital.energy
    );
    assert!(by_singlet.parameters.len() < by_spin_orbital.parameters.len());

    // The final state is a singlet: <S^2> = 0 to roundoff.
    let (_, s2) = spin_operators(&ctx, &singlet.encoding);
    let basis = singlet.register("test").unwrap();
    let state = by_singlet.state.as_slice();
    let applied = s2.apply(&ctx, basis, state).unwrap();
    let spin_squared: C64 = state
        .iter()
        .zip(applied.as_slice())
        .map(|(a, b)| a.conj() * *b)
        .sum();
    println!("<S^2> of the singlet-pool state = {:.3e}", spin_squared.re);
    assert!(spin_squared.re.abs() < 1e-8 && spin_squared.im.abs() < 1e-8);
}

#[test]
fn a_singlet_pool_is_kept_whole_by_tapering_and_still_reaches_the_energy() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let plain = three_site_problem(&ctx, TRIMER, REPULSION, 0., "singlet");
    let mut tapered = three_site_problem(&ctx, TRIMER, REPULSION, 0., "singlet");
    tapered.taper().unwrap();
    assert!(tapered.taper.is_some());
    assert_eq!(tapered.pool.len(), plain.pool.len());
    assert!(tapered.dropped.is_empty());
    let untapered = plain.solve(&adaptive(), None).unwrap();
    let result = tapered.solve(&adaptive(), None).unwrap();
    assert!(result.success, "{}", result.message);
    assert!((result.energy - untapered.energy).abs() < 1e-8);
}

#[test]
fn point_group_pruning_reads_the_singlet_labels_and_keeps_every_generator_that_can_move() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    // The middle site is odd under a mirror: no single electron hops to or from it, but a pair
    // does (an even excitation), so the pair double into it is coupled to the reference.
    let hopping = [[-0.9, 0., 0.2], [0., 0.4, 0.], [0.2, 0., 0.6]];
    let whole = three_site_problem(&ctx, hopping, REPULSION, 0.35, "singlet");
    let mut pruned = three_site_problem(&ctx, hopping, REPULSION, 0.35, "singlet");
    let one = C64::new(1., 0.);
    let mirror =
        CrystalPointSymmetry::new(vec!["sigma".into()], vec![vec![one, -one, one]]).unwrap();
    pruned.prune_by_point_group(&mirror).unwrap();
    let kept: Vec<_> = pruned.pool.iter().map(|g| g.label.as_str()).collect();
    println!("kept {kept:?} of {}", whole.pool.len());
    // The single into the odd orbital, and the double that puts one electron in each of the odd
    // and an even orbital, change the irrep; the pair excitations into one orbital do not.
    assert_eq!(kept, ["SS(0->2)", "SD(0,0->1,1)", "SD(0,0->2,2)"]);
    let by_whole = whole.solve(&adaptive(), None).unwrap();
    let by_pruned = pruned.solve(&adaptive(), None).unwrap();
    assert!(by_whole.success && by_pruned.success);
    // The pair hop makes the kept double a step of the run, so the energy test can fail: a
    // wrongly dropped `SD(0,0->1,1)` would leave the energy above the whole pool's.
    assert!(by_pruned.labels.iter().any(|l| l == "SD(0,0->1,1)"));
    assert!(by_whole.energy < by_whole.reference - 1e-3);
    assert!((by_whole.energy - by_pruned.energy).abs() < 1e-9);

    // The symmetry sector takes the same characters as labels: the pool is untouched, the basis
    // is smaller than the number sector's nine determinants, and the energy is the same.
    let space = Space::Pauli {
        number_conserving: true,
    };
    let mut sector = three_site_in(&ctx, hopping, REPULSION, 0.35, space, "singlet");
    sector.prune_by_point_group(&mirror).unwrap();
    sector.attach_register(Register::Symmetry, false).unwrap();
    assert_eq!(sector.pool.len(), pruned.pool.len());
    let size = sector.register("test").unwrap().len();
    let by_sector = sector.solve(&adaptive(), None).unwrap();
    println!(
        "symmetry sector: {size} of 9 determinants, E = {:.12}",
        by_sector.energy
    );
    assert!(size < 9);
    assert!(by_sector.success, "{}", by_sector.message);
    assert!((by_sector.energy - by_whole.energy).abs() < 1e-9);
}

#[test]
fn the_singlet_pool_refuses_a_spinor_model_an_open_shell_reference_and_excited_levels_by_name() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    fn refusal(error: Error) -> String {
        match error {
            Error::Unsupported(message) => message,
            other => panic!("expected a refusal by name, got {other:?}"),
        }
    }
    // A spinor model: its spin slots are not spins.
    let encoding = Encoding::new("jordan_wigner", 4, [1, 1]).unwrap();
    let terms = [("ZIII", 0.3), ("IIZI", 0.1), ("XIXI", 0.2), ("YIYI", 0.2)];
    let mixing = Operator::new(
        &ctx,
        4,
        &terms
            .iter()
            .map(|(label, value)| (label.to_string(), C64::new(*value, 0.)))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut spinor =
        QuantumProblem::spinor_in(&ctx, encoding, mixing, Space::Sector, false, true).unwrap();
    let message = refusal(spinor.use_pool("singlet", true).unwrap_err());
    assert!(message.contains("singlet"), "{message}");
    assert_eq!(spinor.pool_name, "spin-orbit");

    // An open-shell reference has no singlet.
    let open = Encoding::new("jordan_wigner", 8, [2, 1]).unwrap();
    let message = refusal(
        pools::build::<f64>(&ctx, &open, "singlet", true)
            .err()
            .unwrap(),
    );
    assert!(message.contains("closed-shell"), "{message}");

    // A subspace calculation and a deflation would leave the singlets out or mix the spins.
    let problem = three_site_problem(&ctx, TRIMER, REPULSION, 0., "singlet");
    let message = refusal(problem.subspace_ref_rows(2).unwrap_err());
    assert!(message.contains("singlet"), "{message}");
    let message = refusal(
        problem
            .energy_levels(&SolveOptions::default(), 2, 1, None, 0)
            .err()
            .unwrap(),
    );
    assert!(message.contains("singlet"), "{message}");
}
