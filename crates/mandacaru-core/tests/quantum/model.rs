//! The Hamiltonian of a molecular model, its two groups and its operator pool: the bits do not
//! move with the thread count or with the memory the rows of fermion terms are mapped in, and
//! they are those of a serial reference built from the model's own fermion terms. The rows are
//! mapped on lanes and merged in the order of a serial visit, so every coefficient must keep the
//! bits of that visit.
use mandacaru_algebra::{Encoding, Operator, Term};
use mandacaru_math::{Context, Error, C64};
use mandacaru_molecular::transform::Model;
use mandacaru_quantum::{ModelProblem, QuantumProblem};

/// A deterministic stream in `[-1, 1)`.
struct Stream(u64);
impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 52) as f64) - 1.
    }
}

/// The integrals of a model over `m` spatial orbitals, or over `2 m` spin-orbitals for a spinor
/// model: a Hermitian one-body matrix and `sum_k L_k[p, r] L_k[q, s]` over Hermitian matrices
/// (real symmetric for a spin-free model, complex for a spinor one, whose tensor stays dense).
struct Integrals {
    m: usize,
    particles: [usize; 2],
    spinor: bool,
    one: Vec<C64>,
    two: Vec<C64>,
}

fn integrals(m: usize, particles: [usize; 2], spinor: bool) -> Integrals {
    let n = if spinor { 2 * m } else { m };
    let mut stream = Stream(11);
    let mut hermitian = |scale: f64| {
        let mut matrix = vec![C64::new(0., 0.); n * n];
        for p in 0..n {
            for q in p..n {
                let real = scale * stream.next();
                let imaginary = if spinor && q > p {
                    0.3 * scale * stream.next()
                } else {
                    0.
                };
                matrix[p * n + q] = C64::new(real, imaginary);
                matrix[q * n + p] = C64::new(real, -imaginary);
            }
        }
        matrix
    };
    let one = hermitian(1.);
    let factors = [hermitian(0.5), hermitian(0.4), hermitian(0.3)];
    let mut two = vec![C64::new(0., 0.); n * n * n * n];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    two[((p * n + q) * n + r) * n + s] =
                        factors.iter().map(|l| l[p * n + r] * l[q * n + s]).sum();
                }
            }
        }
    }
    Integrals {
        m,
        particles,
        spinor,
        one,
        two,
    }
}

fn model_of(ctx: &Context, ints: &Integrals) -> Model {
    let mut one = ctx.allocate::<C64>(ints.one.len()).unwrap();
    one.as_mut_slice().copy_from_slice(&ints.one);
    let mut two = ctx.allocate::<C64>(ints.two.len()).unwrap();
    two.as_mut_slice().copy_from_slice(&ints.two);
    Model::new(ctx, ints.m, ints.particles, one, two, 0.7, ints.spinor).unwrap()
}

type Bits = Vec<(u64, u64, u64, u64)>;

fn bits(operator: &Operator) -> Bits {
    operator
        .terms
        .iter()
        .map(|t| {
            (
                t.x,
                t.z,
                t.coefficient.re.to_bits(),
                t.coefficient.im.to_bits(),
            )
        })
        .collect()
}

/// A Hamiltonian and its groups, as bits.
fn bits_with_groups(operator: &Operator) -> (Bits, Vec<Bits>) {
    (
        bits(operator),
        operator.decomposition.iter().map(bits).collect(),
    )
}

/// Every coefficient of the Hamiltonian and its groups, and of each pool generator (with its
/// label), as bits.
fn digest(problem: &QuantumProblem) -> ((Bits, Vec<Bits>), Vec<(String, Bits)>) {
    (
        bits_with_groups(&problem.hamiltonian),
        problem
            .pool
            .iter()
            .map(|g| (g.label.clone(), bits(&g.operator)))
            .collect(),
    )
}

/// The Hamiltonian of a model and its groups the plain way, from the fermion terms it lists:
/// each mapped by `Encoding::monomial` (the operator algebra, one ladder after another), scaled
/// by its coefficient, and merged in the order of the list by `Operator::from_terms`. The groups
/// are the one-body terms (two ladders) and the two-body terms (four), as the model keeps them.
fn reference(ctx: &Context, model: &Model, mapping: &str) -> (Bits, Vec<Bits>) {
    let encoding = Encoding::new(mapping, 2 * model.m, model.particles).unwrap();
    let (mut all, mut one_body, mut two_body) = (Vec::new(), Vec::new(), Vec::new());
    for (ladders, coefficient) in model.fermion_terms().unwrap() {
        for t in encoding.monomial(ctx, &ladders).unwrap().terms {
            let term = Term {
                coefficient: t.coefficient * coefficient,
                ..t
            };
            all.push(term);
            match ladders.len() {
                2 => one_body.push(term),
                4 => two_body.push(term),
                _ => {}
            }
        }
    }
    let operator =
        |terms: Vec<Term>| Operator::from_terms(ctx, encoding.n_qubits(), terms).unwrap();
    let groups = [one_body, two_body]
        .into_iter()
        .map(operator)
        .filter(|group| !group.terms.is_empty())
        .map(|group| bits(&group))
        .collect();
    (bits(&operator(all)), groups)
}

#[test]
fn the_hamiltonian_and_the_pool_of_a_model_have_the_bits_of_every_thread_count() {
    let ints = integrals(5, [2, 2], false);
    let run = |threads: usize| {
        let ctx = Context::new(Some(threads), 256 << 20).unwrap();
        let model = model_of(&ctx, &ints);
        let problem = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        (digest(&problem), ctx.workers_total())
    };
    // Lanes run as counted workers of the pool whatever the load (whether two overlap does not).
    let (serial, serial_workers) = run(1);
    assert_eq!((serial.0).1.len(), 2, "a one-body and a two-body group");
    assert!((serial.0).0.len() > 100 && serial.1.len() > 30);
    for threads in [2, 4] {
        let (digest, workers) = run(threads);
        assert!(
            workers > serial_workers,
            "{threads} threads ran no lane: {workers} workers against {serial_workers}"
        );
        assert!(digest == serial, "{threads} threads moved a coefficient");
    }
}

/// The operator of a model is the plain list of its fermion terms, mapped and merged one after
/// another, on every branch of the dense visit: Jordan-Wigner, parity and Bravyi-Kitaev, the
/// parity encoding that drops two qubits for a spin-free model, and the spinor model (a single
/// spin block over `2 m` orbitals).
#[test]
fn the_operator_of_a_model_is_the_serial_reference_of_its_fermion_terms() {
    let spin_free = integrals(5, [2, 2], false);
    let spinor = integrals(3, [2, 1], true);
    let plain = Context::new(Some(1), 256 << 20).unwrap();
    let cases = [
        (&spin_free, "jordan_wigner"),
        (&spin_free, "parity"),
        (&spin_free, "bravyi_kitaev"),
        (&spin_free, "parity_reduced"),
        (&spinor, "jordan_wigner"),
        (&spinor, "parity"),
        (&spinor, "bravyi_kitaev"),
    ];
    for (ints, mapping) in cases {
        let label = format!("{mapping}, spinor {}", ints.spinor);
        let (want, want_groups) = reference(&plain, &model_of(&plain, ints), mapping);
        assert!(want.len() > 50, "{label}: a trivial reference");
        assert_eq!(want_groups.len(), 2, "{label}");
        for threads in [1, 4] {
            let ctx = Context::new(Some(threads), 256 << 20).unwrap();
            let operator = model_of(&ctx, ints).operator(&ctx, mapping).unwrap();
            let (got, groups) = bits_with_groups(&operator);
            assert!(
                got == want,
                "{label}, {threads} threads: the operator moved"
            );
            assert!(
                groups == want_groups,
                "{label}, {threads} threads: a group moved"
            );
        }
    }
}

/// A window of rows is cut to the free budget, and one row is the floor. The smallest limit the
/// four-thread build runs under is found by halving; the bits at that limit are those of the
/// roomy build, which needs more memory and runs more rows at once, and the build takes more
/// regions of lanes (a window each). A limit below the worst case of one row is refused by name,
/// with every byte given back.
#[test]
fn a_tight_budget_cuts_the_window_and_one_row_is_the_floor() {
    let ints = integrals(5, [2, 2], false);
    // What the model alone holds; a limit is that and `headroom` bytes above it.
    let used = {
        let ctx = Context::new(Some(1), 256 << 20).unwrap();
        let _model = model_of(&ctx, &ints);
        ctx.memory_used()
    };
    struct Build {
        result: Result<(Bits, Vec<Bits>), Error>,
        peak: usize,
        regions: usize,
        kept: usize,
    }
    let build = |threads: usize, headroom: usize| {
        let ctx = Context::new(Some(threads), used + headroom).unwrap();
        let model = model_of(&ctx, &ints);
        let result = model
            .operator(&ctx, "jordan_wigner")
            .map(|o| bits_with_groups(&o));
        Build {
            result,
            peak: ctx.memory_peak(),
            regions: ctx.workers_total(),
            kept: ctx.memory_used(),
        }
    };
    // The worst case of a row of the dense visit: `(spins + spins^2 n^2) * 16` Pauli terms.
    let one_row = (2 + 4 * 25) * 16 * size_of::<(Term, bool)>();

    let roomy = build(4, 256 << 20);
    let want = roomy.result.unwrap();
    // The smallest headroom in `0..=roomy.peak - used` the build runs under, to one part in 64.
    let (mut fails, mut runs) = (0, roomy.peak - used);
    while runs - fails > runs / 64 {
        let middle = fails + (runs - fails) / 2;
        match build(4, middle).result {
            Ok(_) => runs = middle,
            Err(Error::Budget { .. }) => fails = middle,
            Err(other) => panic!("a limit of {middle} bytes was refused as {other}"),
        }
    }
    let tight = build(4, runs);
    assert!(
        tight.result.unwrap() == want,
        "a cut window moved a coefficient"
    );
    assert!(tight.peak <= used + runs);
    assert!(
        roomy.peak - used > runs,
        "the roomy build needed {} bytes, the tight one ran in {runs}",
        roomy.peak - used
    );
    assert!(
        tight.regions > roomy.regions,
        "{} regions of lanes under the tight limit, {} under the roomy one: no window was cut",
        tight.regions,
        roomy.regions
    );
    assert!(
        runs >= one_row,
        "the build ran in {runs} bytes, below the {one_row} of one row"
    );

    for threads in [1, 4] {
        let refused = build(threads, one_row - 1);
        match refused.result {
            Err(Error::Budget { .. }) => {}
            Err(other) => panic!("{threads} threads: refused as {other}, not as a budget"),
            Ok(_) => panic!("{threads} threads: a limit below one row built the operator"),
        }
        assert_eq!(
            refused.kept, used,
            "{threads} threads: a refusal kept memory"
        );
    }
}
