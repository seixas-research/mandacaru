//! The noncollinear start of a spinor crystal: each atom's initial moment along its own unit
//! direction (`PeriodicSetup::directions`). Without spin-orbit coupling the Hamiltonian commutes
//! with a global rotation of the spin, so turning every start direction by one rotation turns the
//! whole SCF with it: the energy and the size of the magnetization do not change. A cell of three
//! H atoms on `lda-fr` with its coupling scaled to zero, moments on the two outer atoms, one start
//! canted by 60 degrees.
mod berry_support;
mod setup_shells_support;

use berry_support::{h2_chain, solve_scaled_directed, Cell};

/// `v` turned by `angle` about the unit `axis` (Rodrigues).
fn turn(v: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let (c, s) = (angle.cos(), angle.sin());
    let dot: f64 = (0..3).map(|i| axis[i] * v[i]).sum();
    let cross = [
        axis[1] * v[2] - axis[2] * v[1],
        axis[2] * v[0] - axis[0] * v[2],
        axis[0] * v[1] - axis[1] * v[0],
    ];
    std::array::from_fn(|i| v[i] * c + cross[i] * s + axis[i] * dot * (1. - c))
}

#[test]
fn a_global_rotation_of_the_start_moments_leaves_a_crystal_without_spin_orbit_unchanged() {
    let cell = Cell {
        symbols: vec!["H", "H", "H"],
        fractional: vec![
            [1.4 / 6., 0.5, 0.5],
            [3.0 / 6., 0.55, 0.5],
            [4.6 / 6., 0.5, 0.52],
        ],
        moments: vec![1., 0., 1.],
        spinor: true,
        ..h2_chain("lda-fr", "lda")
    };
    let third = std::f64::consts::PI / 3.;
    let start = vec![[0., 0., 1.], [0., 0., 1.], [third.sin(), 0., third.cos()]];
    let norm = (0.3f64 * 0.3 + 0.5 * 0.5 + 0.8 * 0.8).sqrt();
    let axis = [0.3 / norm, -0.5 / norm, 0.8 / norm];
    let turned: Vec<[f64; 3]> = start.iter().map(|&d| turn(d, axis, 1.1)).collect();
    let a = solve_scaled_directed(&cell, "SZ", 0., start);
    let b = solve_scaled_directed(&cell, "SZ", 0., turned);
    let (a, b) = (&a.state, &b.state);
    eprintln!(
        "H3, spin-orbit zeroed: E {:.12} / {:.12} Ha (gap {:.2e}), |M| {:.9} / {:.9}",
        a.free_energy,
        b.free_energy,
        (a.free_energy - b.free_energy).abs(),
        a.magnetization,
        b.magnetization
    );
    assert!(a.converged && b.converged);
    assert!(
        a.magnetization > 0.5,
        "the cell is not magnetic: {}",
        a.magnetization
    );
    assert!((a.free_energy - b.free_energy).abs() < 1e-9);
    assert!((a.magnetization - b.magnetization).abs() < 1e-6);
}
