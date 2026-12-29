//! The all-electron basis specifications the harnesses share. `NAO_*` are confined numerical
//! orbitals on atom-centered grids. `GTO_*` are native Gaussian recipes, which are integrated on
//! the uniform grid: the tests of that grid (supercells, rank scatter, thread layout, grid
//! symmetry) use them.
#![allow(dead_code)]

macro_rules! nao_ae {
    ($zeta:literal, $polarization:literal) => {
        concat!(
            r#"{"name":"NAO-AE","n_zeta":"#,
            $zeta,
            r#","n_polarization":"#,
            $polarization,
            r#","onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#
        )
    };
}

/// One function per occupied shell.
pub const NAO_SZ: &str = nao_ae!("1", "0");
/// Two functions per valence shell (two on hydrogen).
pub const NAO_DZ: &str = nao_ae!("2", "0");
/// Two functions per valence shell and one polarization shell (five on hydrogen).
pub const NAO_DZP: &str = nao_ae!("2", "1");

/// One contracted function per occupied shell.
pub const GTO_MINIMAL: &str = r#"{"name":"gaussian","recipe":{"core":[3],"valence":[3],"tight":[],"polarization":[],"polarization_h":[],"diffuse":[],"diffuse_h":[]}}"#;
/// Two functions per valence shell (two on hydrogen).
pub const GTO_SPLIT: &str = r#"{"name":"gaussian","recipe":{"core":[3],"valence":[2,1],"tight":[],"polarization":[],"polarization_h":[],"diffuse":[],"diffuse_h":[]}}"#;
/// Split valence with one p shell on hydrogen (five functions on hydrogen).
pub const GTO_SPLIT_P: &str = r#"{"name":"gaussian","recipe":{"core":[3],"valence":[2,1],"tight":[],"polarization":[],"polarization_h":[[1,1]],"diffuse":[],"diffuse_h":[]}}"#;
/// Split valence with two p shells and one d shell on hydrogen (thirteen functions on hydrogen).
pub const GTO_LARGE: &str = r#"{"name":"gaussian","recipe":{"core":[3],"valence":[2,1],"tight":[],"polarization":[],"polarization_h":[[1,2],[2,1]],"diffuse":[],"diffuse_h":[]}}"#;

/// The Gaussian basis of a hydrogen chain with `extra` empty shells per atom: one, two, five or
/// thirteen functions on every atom.
pub fn gto_hydrogen(extra: usize) -> &'static str {
    match extra {
        0 => GTO_MINIMAL,
        1 => GTO_SPLIT,
        2 => GTO_SPLIT_P,
        6 => GTO_LARGE,
        other => panic!("no hydrogen basis with {other} empty shells"),
    }
}
