//! Linear response and real time of a NAO-AE crystal at `q = 0` (the optical response of the
//! insulating cell): the roots of the independent, Hartree and adiabatic kernels, the f-sum rule
//! within the basis, the spin classes, and the k mesh against the Gamma supercell it folds into.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{excitations, real_time, Problem},
    response::{Kernel, Request, Response},
    solid::realtime::Request as Kick,
    Options,
};

fn spec(size: u8) -> String {
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}}"#
    )
}

/// H2 along z in a cube of edge `a` (Bohr).
fn hydrogen(a: f64, size: u8, functional: &str) -> Problem {
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[a / 2., a / 2., a / 2. - 0.7], [a / 2., a / 2., a / 2. + 0.7]],
        cell: [[a, 0., 0.], [0., a, 0.], [0., 0., a]],
        spec: spec(size),
        options: Options {
            functional: functional.into(),
            tolerance: 1e-9,
            ..Default::default()
        },
    }
}

/// A chain of H2 units along z, `cells` of them per cell edge `3 cells` Bohr, on a k mesh of
/// `mesh` points along the chain.
fn chain(cells: usize, mesh: usize) -> Problem {
    let mut numbers = vec![];
    let mut positions = vec![];
    for c in 0..cells {
        numbers.extend([1, 1]);
        positions.push([2., 2., 3. * c as f64]);
        positions.push([2., 2., 3. * c as f64 + 1.4]);
    }
    Problem {
        numbers,
        ghosts: vec![],
        positions,
        cell: [[4., 0., 0.], [0., 4., 0.], [0., 0., 3. * cells as f64]],
        spec: spec(0),
        options: Options {
            functional: "lda".into(),
            mesh: [1, 1, mesh],
            tolerance: 1e-9,
            ..Default::default()
        },
    }
}

fn request(kernel: Kernel, tda: bool, triplet: bool) -> Request {
    Request {
        tda,
        kernel,
        triplet,
        roots: 6,
        bands: 0,
        mesh_points: 1,
    }
}

fn respond(problem: &Problem, kernel: Kernel, tda: bool, triplet: bool) -> Response {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let (output, response) = excitations::<f64>(&ctx, problem, &request(kernel, tda, triplet)).unwrap();
    assert!(output.converged);
    response
}

fn energies(r: &Response) -> Vec<f64> {
    r.roots.iter().map(|root| root.energy).collect()
}

#[test]
fn the_hartree_kernel_raises_the_singlet_and_leaves_the_triplet_at_the_orbital_gaps() {
    let p = hydrogen(6., 1, "lda");
    let independent = respond(&p, Kernel::Independent, true, false);
    // The lowest independent root is the smallest orbital gap of the cell.
    assert!((independent.roots[0].energy - independent.onset).abs() < 1e-12);
    let singlet = respond(&p, Kernel::Hartree, true, false);
    let triplet = respond(&p, Kernel::Hartree, true, true);
    for ((s, t), i) in energies(&singlet).iter().zip(energies(&triplet)).zip(energies(&independent)) {
        // A triplet has no Hartree change: its roots are the orbital gaps (a root of a degenerate
        // pair may swap places with its partner only within the pair).
        assert!((t - i).abs() < 1e-9, "{t} {i}");
        assert!(*s > i + 0.01, "{s} {i}");
    }
}

#[test]
fn the_adiabatic_triplet_lies_below_the_singlet_and_the_full_response_below_tamm_dancoff() {
    let p = hydrogen(6., 1, "lda");
    let tda = respond(&p, Kernel::Adiabatic, true, false);
    let casida = respond(&p, Kernel::Adiabatic, false, false);
    let triplet = respond(&p, Kernel::Adiabatic, false, true);
    assert!(triplet.roots[0].energy < casida.roots[0].energy);
    // The bright root (the second) is lowered by the de-excitation coupling.
    assert!(casida.roots[1].energy < tda.roots[1].energy);
    assert!(tda.roots[1].energy - casida.roots[1].energy < 0.05);
    // A triplet carries no dipole.
    assert!(triplet.roots.iter().all(|r| r.moment.iter().all(|m| m.norm() < 1e-12)));
}

#[test]
fn the_f_sum_of_the_full_response_does_not_depend_on_the_kernel_and_stays_below_the_electron_count() {
    let p = hydrogen(6., 1, "lda");
    let independent = respond(&p, Kernel::Independent, false, false).f_sum();
    let casida = respond(&p, Kernel::Adiabatic, false, false);
    for a in 0..3 {
        assert!(
            (independent[a] - casida.f_sum()[a]).abs() < 1e-8,
            "{} {}",
            independent[a],
            casida.f_sum()[a]
        );
        // The bound-state fraction of the oscillator strength of a small basis.
        assert!(independent[a] > 0.3 * casida.electrons && independent[a] < casida.electrons);
    }
    // The bond axis (z) and the transverse axes (x, y) of the molecule are not equivalent; x == y.
    assert!((independent[0] - independent[1]).abs() < 1e-9);
}

#[test]
fn the_dipole_of_the_molecule_is_along_its_axis_and_the_first_root_is_dark() {
    let p = hydrogen(6., 1, "lda");
    let r = respond(&p, Kernel::Adiabatic, true, false);
    // sigma_g -> sigma_g (dark), then sigma_g -> sigma_u (along the bond).
    assert!(r.roots[0].moment.iter().all(|m| m.norm() < 1e-9));
    let bright = &r.roots[1];
    assert!(bright.moment[2].norm() > 1e-2);
    assert!(bright.moment[0].norm() < 1e-9 && bright.moment[1].norm() < 1e-9);
    // The static dielectric constant exceeds one.
    assert!(r.static_tensor()[2][2] > 1.);
}

#[test]
fn a_k_mesh_of_a_chain_has_its_roots_among_those_of_the_supercell_at_gamma() {
    // Three cells folded into a supercell at Gamma: the vertical transitions of the mesh
    // (k = 0 and the merged pair +-1/3) are among the supercell's roots.
    let mesh = respond(&chain(1, 3), Kernel::Adiabatic, true, false);
    let big = respond(&chain(3, 1), Kernel::Adiabatic, true, false);
    let folded = energies(&big);
    for root in mesh.roots.iter().take(3) {
        let nearest = folded
            .iter()
            .map(|e| (e - root.energy).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(nearest < 2e-5, "{} not in the supercell roots (nearest {nearest})", root.energy);
    }
}

#[test]
fn the_real_time_spectrum_peaks_at_the_linear_response_pole() {
    let p = hydrogen(6., 0, "lda");
    let pole = respond(&p, Kernel::Adiabatic, false, false)
        .roots
        .iter()
        .find(|r| r.moment[2].norm() > 1e-3)
        .unwrap()
        .energy;
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let kick = Kick {
        direction: [0., 0., 1.],
        strength: 1e-3,
        time_step: 0.5,
        steps: 40,
    };
    let (_, run) = real_time::<f64>(&ctx, &p, &kick).unwrap();
    assert!(run.norm_error < 1e-8, "{}", run.norm_error);
    let mut best = (0., f64::NEG_INFINITY);
    for i in 1..400 {
        let e = 0.3 + 0.004 * i as f64;
        let im = run.epsilon(e, 0.02)[2].im;
        if im > best.1 {
            best = (e, im);
        }
    }
    assert!((best.0 - pole).abs() < 0.03, "{} {pole}", best.0);
}

#[test]
fn a_spin_polarized_cell_of_zero_moment_has_the_singlet_and_the_triplet_roots() {
    // Two equal spin populations: the spin-conserving roots of the unrestricted response are the
    // singlet and the triplet roots of the restricted one together.
    let restricted = hydrogen(6., 1, "lda");
    let mut polarized = hydrogen(6., 1, "lda");
    polarized.options.moment = Some(0.);
    let mut expected = energies(&respond(&restricted, Kernel::Adiabatic, true, false));
    expected.extend(energies(&respond(&restricted, Kernel::Adiabatic, true, true)));
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let found = energies(&respond(&polarized, Kernel::Adiabatic, true, false));
    for (e, f) in expected.iter().zip(&found).take(4) {
        assert!((e - f).abs() < 1e-6, "{e} {f}");
    }
}

#[test]
fn float32_roots_follow_float64() {
    let p = hydrogen(6., 0, "lda");
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let wide = respond(&p, Kernel::Adiabatic, false, false);
    let (_, narrow) = excitations::<f32>(&ctx, &p, &request(Kernel::Adiabatic, false, false)).unwrap();
    assert_eq!(wide.roots.len(), narrow.roots.len());
    for (a, b) in wide.roots.iter().zip(&narrow.roots) {
        assert!((a.energy - b.energy).abs() < 2e-4, "{} {}", a.energy, b.energy);
    }
}
