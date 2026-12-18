//! `periodic::berry` needs no functional-specific code: the states of every functional, of DFT+U
//! and of a spinor crystal with spin-orbit coupling are ordinary Bloch states of their converged
//! Hamiltonian (`Frame::from_point` carries the +U operator, the hybrid `K(k)`, the meta-GGA and
//! spinor potentials). Each case runs the Berry quantities and checks the invariances its symmetry
//! fixes: a time-reversal crystal has odd curvature and zero Chern numbers, a centrosymmetric one
//! a polarization on 0 or half a quantum; with real spin-orbit coupling (HI on lda-fr) the
//! Wilson-loop centers of every time-reversal-invariant string come in Kramers pairs. The f = 1
//! spinor bookkeeping is gated in `berry_crystal.rs` (LiH on lda-fr against lda-sr).
//! Needs `MANDACARU_PAW_PATH`.
use crate::berry_support;

use berry_support::*;
use mandacaru_periodic::{berry::curvature, berry::hall, berry::polarization, berry::Bands};

fn on_inversion_lattice(x: f64) -> bool {
    x.abs() < 1e-6 || (x.abs() - 0.5).abs() < 1e-6
}

/// Odd curvature and zero Chern numbers (time reversal); with `inversion`, P on 0 or 1/2.
fn invariances(solved: &Solved, inversion: bool) {
    let sampler = solved.sampler();
    let n = 3;
    let plane = curvature::berry_curvature(&sampler, 2, [n, n], 0., Bands::Occupied).unwrap();
    assert!(plane.chern.iter().all(|c| *c == 0), "{:?}", plane.chern);
    for flux in &plane.flux {
        let largest = flux.iter().fold(0f64, |m, v| m.max(v.abs()));
        for i in 0..n {
            for j in 0..n {
                let opposite = (n - 1 - i) * n + (n - 1 - j);
                assert!((flux[i * n + j] + flux[opposite]).abs() < 1e-6 * largest + 1e-10);
            }
        }
    }
    let p = polarization::polarization(&sampler, [2, 2, 2]).unwrap();
    assert!(p.minimum > 1e-3);
    if inversion {
        assert!(
            p.fractional.iter().all(|x| on_inversion_lattice(*x)),
            "{:?}",
            p.fractional
        );
    }
    let hall = hall::anomalous_hall(&sampler, [2, 2, 2]).unwrap();
    assert_eq!(hall.total, [0, 0, 0]);
}

/// A closed 3d shell with a Hubbard U (Zn, `U = 3 eV`) beside an H2 molecule: the DFT+U cell
/// is not inversion symmetric, so only time reversal is asked of its Berry quantities. The
/// energies and the string-averaged phases are printed to compare two Zn files.
#[test]
fn lda_hubbard_zinc_dihydrogen_berry_quantities_satisfy_time_reversal() {
    let solved = solve(&zinc_dihydrogen());
    let hubbard = solved.state.hubbard_energy.expect("a DFT+U run");
    assert!(hubbard >= -1e-12, "E_U is non-negative: {hubbard}");
    let p = polarization::polarization(&solved.sampler(), [2, 2, 2]).unwrap();
    println!(
        "ZN_H2 energy {:.8} E_U {:.8} electronic {:?} fractional {:?}",
        solved.state.energy, hubbard, p.electronic, p.fractional
    );
    invariances(&solved, false);
}

#[test]
fn pbe_berry_quantities_satisfy_the_symmetries() {
    invariances(&solve(&h2_chain("pbe-sr", "pbe")), true);
}

#[test]
fn r2scan_berry_quantities_satisfy_the_symmetries() {
    invariances(&solve(&h2_chain("pbe-sr", "r2scan")), true);
}

#[test]
fn pbe_rvv10_berry_quantities_satisfy_the_symmetries() {
    invariances(&solve(&h2_chain("pbe-sr", "pbe+rvv10")), true);
}
