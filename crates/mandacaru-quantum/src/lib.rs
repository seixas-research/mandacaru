//! Quantum problems, solvers, symmetries, and ansatz search. All energies are Hartree; qubit zero is the MSB.
pub mod born_charges;
pub mod deflation;
pub mod dynamics;
pub mod energy_error;
pub mod evolution;
pub mod execution;
pub mod expressibility;
pub mod factorization;
pub mod factorized_measurement;
pub mod fermion_terms;
pub mod hva;
pub mod lagrangian;
pub mod measurement;
pub mod model;
pub mod optimizer;
pub mod periodic_response;
pub mod pool_measurement;
pub mod pools;
pub mod properties;
pub mod rdm_measurement;
pub mod response;
pub mod search;
pub mod shared;
pub mod solver;
pub mod subspace;
pub mod symmetries;
pub mod tapering;
pub mod term_lists;
pub mod transfer;
pub mod verification;
use mandacaru_algebra::{
    self as algebra, amplitude, parallel, sparse, Basis, Encoding, Operator, Scalar, State,
};
use mandacaru_math::C64;
pub use model::ModelProblem;
pub use solver::{
    GroundSolve, QuantumProblem, Register, SectorSymmetry, SolveOptions, SolveResult, Space,
};
