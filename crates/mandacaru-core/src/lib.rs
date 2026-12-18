//! The top of the engine: Hamiltonian and checkpoint snapshots (`persistence`) and the
//! Slater-type orbital fits (`sto_fit`). The layers below are their own crates
//! (`mandacaru-math` .. `mandacaru-quantum`).

pub mod engine_check;
pub mod persistence;
pub mod sto_fit;
