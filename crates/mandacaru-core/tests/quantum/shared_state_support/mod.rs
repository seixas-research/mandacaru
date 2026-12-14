//! The models and helpers the shared-state tests use: a model molecule on `m` spatial orbitals
//! (H2-sized at two, LiH-sized at six) whose Hamiltonian is built here from spatial integrals,
//! and the runs on one process and on ranks that the tests compare.

use mandacaru_algebra::{Encoding, Operator};
use mandacaru_communications::{InProcess, Ranks, Transport};
use mandacaru_math::{Context, Result, C64};
use mandacaru_quantum::{
    fermion_terms, shared::SharedProblem, solver::Space, QuantumProblem, SolveOptions,
};
use std::ops::Range;

/// The Hamiltonian of the model on `m` spatial orbitals: a one-body part with a graded diagonal
/// and a decaying hopping, a two-body part `<pq|rs> = a f(p, r) f(q, s)` with `f` symmetric (so
/// the operator is Hermitian and conserves both electron counts), and a constant (the nuclear
/// repulsion of a molecule), so the identity string is present.
pub fn hamiltonian(ctx: &Context, encoding: &Encoding, m: usize) -> Operator {
    let mut one = vec![C64::default(); m * m];
    for p in 0..m {
        for q in 0..m {
            let value = if p == q {
                -1.1 + 0.32 * p as f64
            } else {
                -0.19 / (1. + p.abs_diff(q) as f64)
            };
            one[p * m + q] = C64::new(value, 0.);
        }
    }
    let f = |p: usize, r: usize| (-0.8 * p.abs_diff(r) as f64).exp() / (1. + 0.15 * (p + r) as f64);
    let mut two = vec![C64::default(); m * m * m * m];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    two[((p * m + q) * m + r) * m + s] = C64::new(0.42 * f(p, r) * f(q, s), 0.);
                }
            }
        }
    }
    let terms = fermion_terms::from_spatial(ctx, m, false, &one, None, Some(&two), 2e-3).unwrap();
    let h = encoding.map_fermion(ctx, &terms).unwrap();
    let constant = Operator::new(ctx, 2 * m, &[("I".repeat(2 * m), C64::new(0.37, 0.))]).unwrap();
    h.add(ctx, &constant, C64::new(1., 0.)).unwrap()
}

/// The model on `m` orbitals with `particles` electrons of each spin, in `space`.
pub fn problem(ctx: &Context, m: usize, particles: [usize; 2], space: Space) -> QuantumProblem {
    let encoding = Encoding::new("jordan_wigner", 2 * m, particles).unwrap();
    let h = hamiltonian(ctx, &encoding, m);
    QuantumProblem::new_in(ctx, encoding, h, space, false, true).unwrap()
}

/// The register-free form of the same problem: Pauli operators only, the form a distributed
/// state is calculated from (it holds no `2^n` table beside the slices).
pub const FREE: Space = Space::Pauli {
    number_conserving: false,
};

/// A group of `ranks` simulated ranks, one per simulated node so that each has the same 1 GiB
/// budget at any size, and one worker thread each.
pub fn group(ranks: usize) -> InProcess {
    InProcess::new(ranks, 1 << 30)
        .unwrap()
        .with_ranks_per_node(1)
        .unwrap()
}

/// What one rank of a distributed solve reports.
pub struct RankRun {
    pub rows: Range<usize>,
    pub amplitudes: Vec<C64>,
    pub energy: f64,
    pub parameters: Vec<f64>,
    pub indices: Vec<usize>,
    pub history: Vec<f64>,
    pub pool_gradients: Vec<f64>,
}

/// The options of a growth run of at most `max_growth` steps; `sparse_kernels` is off, the
/// kernels the slices run.
pub fn adapt(max_growth: usize) -> SolveOptions {
    SolveOptions {
        adapt: true,
        trotter: true,
        max_growth,
        gradient_tolerance: Some(1e-6),
        sparse_kernels: false,
        ..Default::default()
    }
}

/// The options of a fixed ansatz of every screenable pool operator.
pub fn fixed() -> SolveOptions {
    SolveOptions {
        adapt: false,
        trotter: true,
        sparse_kernels: false,
        ..Default::default()
    }
}

/// The run of `options` by `ranks` ranks, each building the register-free problem on its own
/// context: every rank's report, in rank order. After the solve each rank also reports the pool
/// gradients at the final state.
pub fn solve_on_ranks(
    ranks: usize,
    m: usize,
    particles: [usize; 2],
    options: &SolveOptions,
) -> Result<Vec<RankRun>> {
    group(ranks).run(|rank| {
        let ctx = rank.context();
        let built = problem(ctx, m, particles, FREE);
        let group = Ranks::on(rank);
        let shared = SharedProblem::new(&built, group)?;
        let run = shared.solve(options)?;
        let forward = shared.forward(&run.indices, &run.parameters)?;
        let pool_gradients = shared.pool_gradients(forward.state(), forward.centered_hpsi())?;
        Ok(RankRun {
            rows: run.state.rows(),
            amplitudes: run.state.amplitudes().to_vec(),
            energy: run.energy,
            parameters: run.parameters,
            indices: run.indices,
            history: run.history,
            pool_gradients,
        })
    })
}

/// The whole state the ranks' slices make, in row order.
pub fn assemble(runs: &[RankRun]) -> Vec<C64> {
    let mut state = Vec::new();
    for run in runs {
        assert_eq!(run.rows.start, state.len(), "slices are contiguous");
        state.extend_from_slice(&run.amplitudes);
    }
    state
}

/// The one-process run on the whole register that the slices are compared with.
pub struct Whole {
    pub energy: f64,
    pub parameters: Vec<f64>,
    pub indices: Vec<usize>,
    pub history: Vec<f64>,
    pub state: Vec<C64>,
    pub pool_gradients: Vec<f64>,
}

pub fn solve_whole(m: usize, particles: [usize; 2], options: &SolveOptions) -> Whole {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let built = problem(&ctx, m, particles, Space::Register);
    let run = built.solve(options, None).unwrap();
    let buffer = run.state.buffer();
    let pool_gradients = built.pool_gradients(&run.state, true).unwrap();
    Whole {
        energy: run.energy,
        parameters: run.parameters.clone(),
        indices: run.indices.clone(),
        history: run.history.clone(),
        state: buffer.as_slice().to_vec(),
        pool_gradients,
    }
}

/// The bits of complex numbers, for a comparison that tells `0.0` from `-0.0`.
pub fn bits(values: &[C64]) -> Vec<(u64, u64)> {
    values
        .iter()
        .map(|v| (v.re.to_bits(), v.im.to_bits()))
        .collect()
}

pub fn real_bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}
