//! Pure-Rust PEXSI (Pole Expansion and Selected Inversion) solver for sparse localized-orbital
//! generalized eigenproblems `H C = S C E`.
//!
//! Architecture:
//! - [`poles`]: Lin-Lu-Ying-E / Jacobi-elliptic conformal-map pole expansion for Fermi-Dirac
//!   density `gamma`, energy-weighted density `W`, Mermin entropy `-T S`, and `dN / dmu`.
//! - [`symbolic`]: Nested-dissection + minimum-degree ordering, elimination tree, symbolic `L`,
//!   and supernode detection (computed once per geometry).
//! - [`factor`]: Deterministic complex-symmetric sparse `LDL^T` + real-symmetric Sylvester
//!   inertia counter.
//! - [`selinv`]: Top-down elimination-tree Selected Inversion (`SelInv`) strictly on `S(L + L^T)`.
//! - [`driver`]: Safeguarded inertia-bracketed Newton/secant chemical-potential solver with
//!   shared-memory (`Context::pool`) and pluggable distributed (MPI) pole reduction.

pub mod driver;
pub mod factor;
pub mod poles;
pub mod selinv;
pub mod symbolic;

pub use driver::{
    estimate_spectral_bounds, evaluate_single_pole, solve_gamma, solve_gamma_with_reducer,
    PexsiOptions, PexsiOutput, PexsiPlan, PolePayload,
};
pub use factor::{
    count_eigenvalues_below, factor_complex_symmetric, real_symmetric_inertia, ComplexLdlt, Inertia,
};
pub use poles::{recommended_poles, Pole, PoleExpansion};
pub use selinv::{extract_on_pattern, selected_inversion, SelectedInverse};
pub use symbolic::SymbolicFactor;
