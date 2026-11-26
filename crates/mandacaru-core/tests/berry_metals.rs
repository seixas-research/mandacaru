//! B2 on DFT metals (`periodic::berry::hall::intrinsic`), checked by relations, not values: a
//! metal's intrinsic Hall conductivity on the affordable meshes is not converged (vera,
//! 2026-11-11: Ni 4^3 is 94% merged plaquettes, Fe 5^3 breaks the cubic symmetry by
//! sigma_yz / sigma_xy = 0.38), so these tests pin what must hold at any mesh.
//! - Non-trivial zeros: a noncentrosymmetric unpolarized metal (BeLi) and a collinear spin-polarized
//!   one (BeB with the B atom displaced) have layers of either sign that cancel.
//! - The intrinsic formula on an insulator is the Chern result; the stride-2 estimate and the
//!   warnings are wired.
//! - Magnetic spin-orbit metals (slow): Ni fcc and Fe bcc, sigma odd in the moment, unchanged by a
//!   left-handed relabeling, along the moment (Ni), with nu_1 = nu_2 (Fe).
//!
//! Needs `MANDACARU_PAW_PATH`.
mod berry_support;
mod setup_shells_support;

use berry_support::*;
use mandacaru_periodic::berry::hall;

#[test]
fn the_intrinsic_formula_on_an_insulator_is_the_chern_result() {
    let solved = solve(&lih("lda-sr"));
    let sampler = solved.sampler();
    let quantized = hall::anomalous_hall(&sampler, [2, 2, 2]).unwrap();
    let weighted = hall::intrinsic(&sampler, [2, 2, 2]).unwrap();
    assert!(!quantized.metallic && weighted.metallic);
    for c in 0..3 {
        for (a, b) in quantized.layers[c][0].iter().zip(&weighted.layers[c][0]) {
            assert!((a - b).abs() < 1e-9, "{c}: {a} against {b}");
        }
    }
    assert_eq!(weighted.merged, 0);
    // The SCF level (from a 2 x 1 x 1 SCF mesh) need not hold the electrons on the Berry mesh;
    // the re-solved one does, and the layers above are B1's at it.
    eprintln!(
        "LiH: the SCF Fermi level would misplace {:.3e} electrons on the 2^3 Berry mesh",
        weighted.scf_electron_error
    );
    assert!(weighted.fermi.is_finite());
}
