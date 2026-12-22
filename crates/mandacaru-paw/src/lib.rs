//! Projector augmented-wave datasets, potentials and projector construction.
pub mod atom_scf;
pub mod atom_terms;
pub mod basis_blocks;
pub mod basis_recipe;
pub mod checks;
pub mod confinement;
pub mod core_correction;
pub mod core_exchange;
pub mod data;
pub mod diagnose;
pub mod digest;
pub mod engine_spin_orbit;
pub mod fields;
pub mod generate;
pub mod lebedev;
pub mod local_split;
pub mod meta_sphere;
pub mod momentum;
pub mod multipole;
pub mod multipole_pairs;
pub mod onecenter;
pub mod onecenter_dataset;
pub mod onecenter_hybrid;
pub mod onecenter_radial;
pub mod onecenter_terms;
pub mod onecenter_xc;
pub mod pair_leaves;
pub mod pair_tables;
pub mod pao;
pub mod pseudize;
pub mod pseudize_tables;
pub mod radial;
pub mod reciprocal_tables;
pub mod record;
pub mod reference_blocks;
pub mod screened_atom;
pub mod screened_polarization;
pub mod shell;
pub mod smooth;
pub mod species_tables;
pub mod spectrum;
pub mod validate;

fn invalid(message: impl Into<String>) -> mandacaru_math::Error {
    mandacaru_math::Error::Invalid(message.into())
}
