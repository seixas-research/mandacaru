//! The engine `Session` (REFACTOR P6): whole calculations run from one validated request, so the
//! interface asks once and the engine sequences the stages. Its first slice is the quantum method
//! on a crystal (`periodic_quantum`): the supercell energy at a geometry and the
//! finite-difference force of the hydrogen-like (HAO) supercell.

pub mod lifecycle;
pub mod periodic_quantum;
