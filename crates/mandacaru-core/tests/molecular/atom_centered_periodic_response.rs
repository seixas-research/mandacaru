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
        positions: vec![
            [a / 2., a / 2., a / 2. - 0.7],
            [a / 2., a / 2., a / 2. + 0.7],
        ],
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
    let (output, response) =
        excitations::<f64>(&ctx, problem, &request(kernel, tda, triplet)).unwrap();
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
    for ((s, t), i) in energies(&singlet)
        .iter()
        .zip(energies(&triplet))
        .zip(energies(&independent))
    {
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
    assert!(triplet
        .roots
        .iter()
        .all(|r| r.moment.iter().all(|m| m.norm() < 1e-12)));
}

#[test]
fn the_f_sum_of_the_full_response_does_not_depend_on_the_kernel_and_stays_below_the_electron_count()
{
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
        assert!(
            nearest < 2e-5,
            "{} not in the supercell roots (nearest {nearest})",
            root.energy
        );
    }
}

#[test]
fn a_shifted_hybrid_mesh_has_the_roots_of_every_momentum() {
    // Two points along the chain shifted by half a spacing fold onto the doubled cell at its zone
    // boundary: the mesh route (orbitals of the two points written as the supercell's) and the
    // self-consistency of that supercell itself must give the same roots, both momenta included.
    let mut p = chain(1, 2);
    p.options.functional = "pbe0".into();
    p.options.shifted = [false, false, true];
    // One helium atom per cell (the supercell has two) with two functions and a tight wall: the
    // supercell's exact exchange stays short.
    p.numbers = vec![2];
    p.positions = vec![[1.6, 1.6, 0.3]];
    // A small cell: fewer plane waves in the exact exchange.
    p.cell = [[3.2, 0., 0.], [0., 3.2, 0.], [0., 0., 2.6]];
    p.spec = r#"{"name":"NAO-AE","n_zeta":2,"n_polarization":0,"onset":3.0,"width":1.5,"wall_radius":4.5,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.into();
    let started = std::time::Instant::now();
    let mesh = respond(&p, Kernel::Adiabatic, true, false);
    let first = started.elapsed().as_secs_f64();
    p.options.fold_mesh = true;
    let supercell = respond(&p, Kernel::Adiabatic, true, false);
    println!(
        "mesh {first:.1} s, supercell {:.1} s",
        started.elapsed().as_secs_f64() - first
    );
    assert_eq!(mesh.transitions, supercell.transitions);
    for (a, b) in mesh.roots.iter().zip(&supercell.roots).take(6) {
        assert!(
            (a.energy - b.energy).abs() < 2e-5,
            "{} {}",
            a.energy,
            b.energy
        );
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
        time_step: 1.0,
        steps: 20,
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
fn a_vanishing_kick_leaves_the_ground_state_stationary_under_the_cached_hartree_map() {
    // The step applies the Hartree map through the tables of its image sums (not the SCF's
    // arithmetic): a ground state that the SCF converged with the uncached map must not drift
    // in the step, so the current of a kick of 1e-8 stays at the size of the kick's own response.
    let p = hydrogen(6., 0, "lda");
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let kick = Kick {
        direction: [0., 0., 1.],
        strength: 1e-8,
        time_step: 1.0,
        steps: 10,
    };
    let (_, run) = real_time::<f64>(&ctx, &p, &kick).unwrap();
    let drift = run
        .current
        .iter()
        .flat_map(|j| j.iter())
        .fold(0f64, |m, v| m.max(v.abs()));
    assert!(drift < 1e-9, "{drift}");
    assert!(run.norm_error < 1e-8, "{}", run.norm_error);
}

#[test]
fn a_float32_step_follows_the_float64_step() {
    let p = hydrogen(6., 0, "lda");
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let kick = Kick {
        direction: [0., 0., 1.],
        strength: 1e-3,
        time_step: 1.0,
        steps: 8,
    };
    let (_, wide) = real_time::<f64>(&ctx, &p, &kick).unwrap();
    let (_, narrow) = real_time::<f32>(&ctx, &p, &kick).unwrap();
    let scale = wide.current.iter().map(|j| j[2].abs()).fold(0., f64::max);
    for (a, b) in wide.current.iter().zip(&narrow.current) {
        assert!((a[2] - b[2]).abs() < 2e-3 * scale, "{a:?} {b:?}");
    }
    assert!(narrow.norm_error < 1e-3, "{}", narrow.norm_error);
}

#[test]
fn the_real_time_spectrum_of_a_hubbard_cell_peaks_at_its_response_pole() {
    // The shell potential is applied to the propagated density inside the step: the spectrum
    // peaks at the pole of the +U response, which lies away from the plain pole.
    let u = mandacaru_models::hubbard_request::Request::parse(r#"{"H": {"l": "s", "U": 8.0}}"#)
        .unwrap();
    let mut p = hydrogen(6., 0, "lda");
    let free = respond(&p, Kernel::Adiabatic, false, false)
        .roots
        .iter()
        .find(|r| r.moment[2].norm() > 1e-3)
        .unwrap()
        .energy;
    p.options.hubbard = Some(u);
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
        time_step: 1.0,
        steps: 20,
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
    assert!((pole - free).abs() > 0.04, "{pole} {free}");
    assert!((best.0 - pole).abs() < 0.03, "{} {pole}", best.0);
}

#[test]
fn the_real_time_spectrum_of_a_hubbard_p_shell_with_a_current_peaks_at_its_response_pole() {
    // A p shell carries the current of the kicked density in the imaginary (antisymmetric) part of
    // its occupations, which the real SCF never forms: the spectrum must still peak at the pole of
    // the +U response (one zeta with one polarization shell, so the p shell is populated).
    let u = mandacaru_models::hubbard_request::Request::parse(r#"{"H": {"l": "p", "U": 8.0}}"#)
        .unwrap();
    let mut p = hydrogen(6., 0, "lda");
    // Confined more tightly than the other tests: fewer lattice images, the same physics.
    p.spec = p
        .spec
        .replace("\"n_polarization\":0", "\"n_polarization\":1")
        .replace(
            "\"onset\":4.0,\"width\":2.0,\"wall_radius\":6.0",
            "\"onset\":2.6,\"width\":1.4,\"wall_radius\":4.0",
        );
    assert!(p.spec.contains("\"wall_radius\":4.0"));
    p.options.tolerance = 1e-8;
    let free = respond(&p, Kernel::Adiabatic, false, false)
        .roots
        .iter()
        .find(|r| r.moment[2].norm() > 1e-3)
        .unwrap()
        .energy;
    p.options.hubbard = Some(u);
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
        time_step: 1.0,
        steps: 20,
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
    assert!((pole - free).abs() > 0.02, "{pole} {free}");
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
    expected.extend(energies(&respond(
        &restricted,
        Kernel::Adiabatic,
        true,
        true,
    )));
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let found = energies(&respond(&polarized, Kernel::Adiabatic, true, false));
    for (e, f) in expected.iter().zip(&found).take(4) {
        assert!((e - f).abs() < 1e-6, "{e} {f}");
    }
}

#[test]
fn a_hubbard_shell_enters_the_kernel_the_same_way_in_both_spin_treatments() {
    // The +U kernel is the constant linear map of the shell occupation change: the restricted
    // singlet and triplet roots with +U are the spin-conserving roots of the unrestricted
    // response with +U (two equal populations), and the +U kernel moves the adiabatic roots.
    let u = mandacaru_models::hubbard_request::Request::parse(r#"{"H": {"l": "s", "U": 4.0}}"#)
        .unwrap();
    let mut restricted = hydrogen(6., 0, "lda");
    restricted.options.hubbard = Some(u);
    let mut polarized = restricted.clone();
    polarized.options.moment = Some(0.);
    let mut expected = energies(&respond(&restricted, Kernel::Adiabatic, true, false));
    expected.extend(energies(&respond(
        &restricted,
        Kernel::Adiabatic,
        true,
        true,
    )));
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let found = energies(&respond(&polarized, Kernel::Adiabatic, true, false));
    for (e, f) in expected.iter().zip(&found).take(4) {
        assert!((e - f).abs() < 1e-6, "{e} {f}");
    }
    let plain = hydrogen(6., 0, "lda");
    let without = respond(&plain, Kernel::Adiabatic, true, true).roots[0].energy;
    let with = respond(&restricted, Kernel::Adiabatic, true, true).roots[0].energy;
    assert!((with - without).abs() > 1e-3, "{with} {without}");
    // float32 follows float64 through the shell kernel.
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let (_, narrow) =
        excitations::<f32>(&ctx, &restricted, &request(Kernel::Adiabatic, true, true)).unwrap();
    assert!((narrow.roots[0].energy - with).abs() < 2e-4);
}

#[test]
fn float32_roots_follow_float64() {
    let p = hydrogen(6., 0, "lda");
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let wide = respond(&p, Kernel::Adiabatic, false, false);
    let (_, narrow) =
        excitations::<f32>(&ctx, &p, &request(Kernel::Adiabatic, false, false)).unwrap();
    assert_eq!(wide.roots.len(), narrow.roots.len());
    for (a, b) in wide.roots.iter().zip(&narrow.roots) {
        assert!(
            (a.energy - b.energy).abs() < 2e-4,
            "{} {}",
            a.energy,
            b.energy
        );
    }
}

/// H2 in a cube of edge `a` as a spinor crystal; `relativity` is the recipe's (`"none"`: no
/// spin-orbit term, the spinor state is the restricted one).
fn spinor_hydrogen(a: f64, size: u8, functional: &str, relativity: &str) -> Problem {
    let mut p = hydrogen(a, size, functional);
    p.spec = p.spec.replace(
        "\"integration_level\":0",
        &format!("\"integration_level\":0,\"relativity\":\"{relativity}\""),
    );
    p.options.spinor = true;
    p
}

#[test]
fn the_real_time_current_of_a_spinor_crystal_without_spin_orbit_is_the_restricted_one() {
    // Without spin-orbit the propagated spinors keep the two spin blocks of the restricted
    // state, so the current of the same kick is the collinear current; with a field and a
    // hybrid-free functional the two propagations agree to the arithmetic of the sums.
    let kick = Kick {
        direction: [0., 0., 1.],
        strength: 1e-3,
        time_step: 1.0,
        steps: 6,
    };
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let (_, collinear) = real_time::<f64>(&ctx, &hydrogen(6., 0, "pbe"), &kick).unwrap();
    let (_, spinor) =
        real_time::<f64>(&ctx, &spinor_hydrogen(6., 0, "pbe", "none"), &kick).unwrap();
    let scale = collinear
        .current
        .iter()
        .map(|j| j[2].abs())
        .fold(0., f64::max);
    assert!(scale > 1e-8, "{scale}");
    for (a, b) in collinear.current.iter().zip(&spinor.current) {
        assert!((a[2] - b[2]).abs() < 1e-6 * scale, "{a:?} {b:?}");
    }
    assert!(spinor.norm_error < 1e-8, "{}", spinor.norm_error);
    // The static paramagnetic sum and the electron count are the restricted ones.
    assert!((collinear.diamagnetic - spinor.diamagnetic).abs() < 1e-6);
    assert!((collinear.electrons - spinor.electrons).abs() < 1e-9);
}

#[test]
fn the_real_time_spectrum_of_a_spin_orbit_crystal_peaks_at_its_response_pole() {
    let p = spinor_hydrogen(6., 0, "lda", "scalar");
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
        time_step: 1.0,
        steps: 20,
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

fn sorted(r: &Response) -> Vec<f64> {
    let mut e = energies(r);
    e.sort_by(|a, b| a.partial_cmp(b).unwrap());
    e
}

#[test]
fn a_spinor_crystal_without_spin_orbit_has_the_singlet_and_the_triplet_roots() {
    // Without spin-orbit the two-component response is the collinear one: the four spinor
    // transitions of the H2 cell are the singlet root and the triplet root three times. The
    // gradient functional goes through the sixteen-field kernel and the flux fields.
    for functional in ["lda", "pbe"] {
        let spinor = spinor_hydrogen(6., 0, functional, "none");
        let restricted = hydrogen(6., 0, functional);
        let mut expected = energies(&respond(&restricted, Kernel::Adiabatic, false, false));
        let triplet = energies(&respond(&restricted, Kernel::Adiabatic, false, true));
        for _ in 0..3 {
            expected.extend(triplet.iter().copied());
        }
        expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let found = sorted(&respond(&spinor, Kernel::Adiabatic, false, false));
        assert_eq!(expected.len(), found.len(), "{functional}");
        for (e, f) in expected.iter().zip(&found) {
            assert!((e - f).abs() < 1e-6, "{functional}: {e} {f}");
        }
        // Tamm-Dancoff too: the triplet lies below the singlet, which carries the dipole.
        let tda = respond(&spinor, Kernel::Adiabatic, true, false);
        let strong = tda
            .roots
            .iter()
            .map(|r| r.moment.iter().map(|m| m.norm_sqr()).sum::<f64>())
            .fold(0., f64::max);
        assert!(strong > 1e-3, "{functional}: {strong}");
    }
}

#[test]
fn the_independent_transitions_of_a_spinor_crystal_with_spin_orbit_come_in_kramers_pairs() {
    // At Gamma every spinor band has its time-reversed partner at the same level, so the
    // transitions (i, a) and their reversed partners are degenerate.
    // One polarization shell per atom: the spin-orbit operator acts on its p functions.
    let mut p = spinor_hydrogen(6., 0, "lda", "scalar");
    p.spec = p
        .spec
        .replace("\"n_polarization\":0", "\"n_polarization\":1");
    let independent = respond(&p, Kernel::Independent, true, false);
    let e = sorted(&independent);
    assert!(e.len() >= 8, "{}", e.len());
    for pair in e.chunks(2) {
        assert!((pair[0] - pair[1]).abs() < 1e-7, "{e:?}");
    }
}

#[test]
fn a_spinor_chain_on_a_k_mesh_has_the_singlet_and_the_triplet_roots_with_its_reversed_partners() {
    // The k and -k points are merged in the SCF list (weight two): the spinor response counts the
    // time-reversed partner with the pair fields `s conj(P)` (charge even, magnetization odd). A
    // magnetized start keeps the whole mesh instead; both must give the collinear roots.
    let restricted = chain(1, 3);
    let mut merged = chain(1, 3);
    merged.options.spinor = true;
    merged.spec = merged.spec.replace(
        "\"integration_level\":0",
        "\"integration_level\":0,\"relativity\":\"none\"",
    );
    let mut whole = merged.clone();
    whole.options.spinor_starts = vec![[0., 0., 1e-9], [0., 0., 1e-9]];
    let mut expected = energies(&respond(&restricted, Kernel::Adiabatic, true, false));
    let triplet = energies(&respond(&restricted, Kernel::Adiabatic, true, true));
    for _ in 0..3 {
        expected.extend(triplet.iter().copied());
    }
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for p in [&merged, &whole] {
        let mut request = request(Kernel::Adiabatic, true, false);
        request.mesh_points = 3;
        let ctx = Context::new(Some(2), 3 << 30).unwrap();
        let (_, response) = excitations::<f64>(&ctx, p, &request).unwrap();
        let found = sorted(&response);
        assert_eq!(expected.len(), found.len());
        for (e, f) in expected.iter().zip(&found) {
            assert!((e - f).abs() < 1e-6, "{e} {f}");
        }
    }
}

#[test]
fn a_spinor_hse06_crystal_without_spin_orbit_has_the_singlet_and_the_triplet_roots() {
    // The exchange terms of the hybrid are the spin-summed pair-potential contractions.
    let restricted = hydrogen(5., 0, "hse06");
    let mut expected = energies(&respond(&restricted, Kernel::Adiabatic, true, false));
    let triplet = energies(&respond(&restricted, Kernel::Adiabatic, true, true));
    for _ in 0..3 {
        expected.extend(triplet.iter().copied());
    }
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let found = sorted(&respond(
        &spinor_hydrogen(5., 0, "hse06", "none"),
        Kernel::Adiabatic,
        true,
        false,
    ));
    assert_eq!(expected.len(), found.len());
    for (e, f) in expected.iter().zip(&found) {
        assert!((e - f).abs() < 1e-6, "{e} {f}");
    }
}

#[test]
fn float32_spinor_roots_follow_float64() {
    let p = spinor_hydrogen(6., 0, "lda", "none");
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let wide = respond(&p, Kernel::Adiabatic, false, false);
    let (_, narrow) =
        excitations::<f32>(&ctx, &p, &request(Kernel::Adiabatic, false, false)).unwrap();
    assert_eq!(wide.roots.len(), narrow.roots.len());
    for (a, b) in wide.roots.iter().zip(&narrow.roots) {
        assert!(
            (a.energy - b.energy).abs() < 2e-4,
            "{} {}",
            a.energy,
            b.energy
        );
    }
}

fn refusal(problem: &Problem) -> String {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    excitations::<f64>(&ctx, problem, &request(Kernel::Adiabatic, true, false))
        .unwrap_err()
        .to_string()
}

#[test]
fn a_smeared_cell_with_partly_filled_bands_refuses_its_response_by_name() {
    let mut smeared = hydrogen(6., 0, "lda");
    smeared.options.smearing = 0.2;
    let message = refusal(&smeared);
    assert!(message.contains("needs whole occupied bands"), "{message}");
}

#[test]
fn a_cell_without_empty_bands_refuses_its_response_by_name() {
    // One zeta of helium: one band, filled.
    let mut helium = hydrogen(6., 0, "lda");
    helium.numbers = vec![2];
    helium.positions = vec![[3., 3., 3.]];
    let message = refusal(&helium);
    assert!(
        message.contains("no occupied or no empty bands"),
        "{message}"
    );
}
