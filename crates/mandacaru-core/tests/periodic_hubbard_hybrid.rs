//! The SCF and the post-processing of a crystal on a screened hybrid with DFT+U
//! (`dev_plan/DFTU_CRPA_PLAN.md` 6.5-6.7, 2026-11-22), `E = E_HSE06[D] + E_U[n(D)]` (option (a) of
//! the design note), unpolarized, on the whole mesh and on its time-reversal half. The crystal is
//! the skew CuH cell on `pbe-sr` with a Cu 3d shell (`periodic_hubbard_hybrid_support`); only
//! energy differences and self-consistency are asserted, never an absolute Cu HSE06 energy (6.13).
//!
//! * gate (i): `U = 0` is plain HSE06 to the last bit, for both forms; `dF/dU` of the reconverged
//!   free energy is `E_U / U` (Hellmann-Feynman, Richardson, with its negative control); the
//!   converged energy is the plain hybrid energy at the same density matrices plus `E_U`, and
//!   the mixed `+U` occupations and exchange operators are both at their fixed point;
//! * gate (vii): `bands_at`, the Berry and Wannier frame rebuild `H(k)` with the exchange `K(k)`
//!   and the +U operator, a frame without either misses by more than 1e-6 Ha; the time-reversal
//!   half of a mesh gives the whole mesh's energy;
//! * the snapshot: `save` and `load` of a hybrid + U crystal reproduce the energy to the bit,
//!   and the loader meets the scope of the setup (spin channels, reduced mesh);
//! * the refusals that remain: two spin channels, a mesh reduced beyond time reversal, a spinor,
//!   and, on a converged crystal, `hubbard_response` and the Bethe-Salpeter kernel. The cRPA
//!   downfolding entry (`Wannier::downfold`) refuses too but is not pinned here: building a
//!   `Wannier` needs an isolated band group and a localization, far beyond this fixture. The
//!   force and stress of this crystal are `periodic_hubbard_hybrid_forces_and_stress.rs`.
//!
//! Needs `MANDACARU_PAW_PATH`. Each slow test is run alone: `MANDACARU_PAW_PATH=... cargo test
//! --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid -- --ignored --exact
//! NAME`.
mod periodic_hubbard_hybrid_support;

use mandacaru_core::{
    math::storage::MatrixSource,
    models::hubbard::Form,
    periodic::{
        analysis::bands_at,
        bloch_mesh::{MeshIndex, Sampler},
        gradient::{scf, Bands, State},
        hubbard_response::sum_over_states_chi0,
        optics::{bse, dielectric::Kernel},
        solver::diagonalize_with_exchange,
        wannier::sampling::Frame,
        Crystal, PeriodicProbe, PeriodicResult,
    },
    quantum::C64,
    Error,
};
use periodic_hubbard_hybrid_support::{
    axial_cuh, build, build_on, context, skew_cuh, solve, tight, Cell, Mesh, CU_D, HARTREE_EV,
};

fn level_bits(r: &PeriodicResult) -> Vec<u64> {
    r.eigenvalues
        .iter()
        .flatten()
        .map(|e| e.to_bits())
        .collect()
}

fn with_u(c: &mut Crystal, u_ev: f64) {
    c.hubbard
        .as_mut()
        .unwrap()
        .set_interaction(u_ev / HARTREE_EV, 0.)
        .unwrap();
}

/// The largest `|x - y|` of two eigenvalue lists.
fn spread(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

#[test]
#[ignore = "slow: 71 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid -- --ignored --exact a_zero_u_hybrid_table_is_plain_hse06_to_the_last_bit"]
fn a_zero_u_hybrid_table_is_plain_hse06_to_the_last_bit() {
    let ctx = context();
    let (_, mut c) = build(&ctx, &skew_cuh(Mesh::Gamma), Some(CU_D));
    let table = c.hubbard.clone().unwrap();
    let options = tight();
    c.hubbard = None;
    let plain = solve(&c, &options);
    assert_eq!(plain.hubbard_energy, None);
    assert!(plain.hubbard.is_none());
    let inert = |form: Form| {
        let mut spec = table.clone();
        spec.form = form;
        spec.set_interaction(0., 0.).unwrap();
        assert!(!spec.is_active());
        spec
    };
    for form in [Form::Dudarev, Form::Liechtenstein] {
        c.hubbard = Some(inert(form));
        let with_table = solve(&c, &options);
        println!(
            "{form:?}: {} iterations (plain {}), free energy bits differ in {:#x} (xor)",
            with_table.history.len(),
            plain.history.len(),
            with_table.free_energy.to_bits() ^ plain.free_energy.to_bits()
        );
        assert_eq!(
            with_table.free_energy.to_bits(),
            plain.free_energy.to_bits()
        );
        assert_eq!(with_table.energy.to_bits(), plain.energy.to_bits());
        assert_eq!(with_table.history.len(), plain.history.len());
        for (a, b) in with_table.history.iter().zip(&plain.history) {
            assert_eq!(a.free_energy.to_bits(), b.free_energy.to_bits());
            assert_eq!(
                a.exchange_residual.map(f64::to_bits),
                b.exchange_residual.map(f64::to_bits)
            );
        }
        assert_eq!(with_table.terms, plain.terms);
        assert_eq!(level_bits(&with_table), level_bits(&plain));
        // The table is reported even when it is inert, and then E_U is exactly zero.
        assert_eq!(with_table.hubbard_energy, Some(0.));
        let report = with_table.hubbard.as_ref().unwrap();
        assert!(report
            .operators
            .iter()
            .all(|o| o.iter().all(|x| *x == C64::default())));
    }
}

/// `(F, E_U)` in eV of the HSE06 + U state at `u_ev` (`J = 0`).
fn free_and_hubbard(c: &mut Crystal, u_ev: f64) -> (f64, f64) {
    with_u(c, u_ev);
    let state = solve(c, &tight());
    (
        state.free_energy * HARTREE_EV,
        state.hubbard_energy.unwrap() * HARTREE_EV,
    )
}

#[test]
#[ignore = "slow: 127 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid -- --ignored --exact the_hellmann_feynman_identity_holds_for_the_hybrid_plus_u_free_energy_and_a_wrong_energy_fails_it"]
fn the_hellmann_feynman_identity_holds_for_the_hybrid_plus_u_free_energy_and_a_wrong_energy_fails_it(
) {
    let ctx = context();
    let (_, mut c) = build(&ctx, &skew_cuh(Mesh::Gamma), Some(CU_D));
    let u0 = 3.;
    let [m2, m1, z, p1, p2] = [-0.2, -0.1, 0., 0.1, 0.2].map(|d| free_and_hubbard(&mut c, u0 + d));
    // `reported` multiplies the Hubbard energy the test reports, F' = F + (reported - 1) E_U and
    // E_U' = reported E_U, while the SCF keeps the production potential: the pair (E', V) is
    // inconsistent on the test side, so no production type carries a verification knob.
    let identity = |reported: f64| {
        let report = |(f, e_u): (f64, f64)| f + (reported - 1.) * e_u;
        let central = |lo: (f64, f64), hi: (f64, f64), d: f64| (report(hi) - report(lo)) / (2. * d);
        let (wide, narrow) = (central(m2, p2, 0.2), central(m1, p1, 0.1));
        let analytic = reported * z.1 / u0;
        (analytic, (4. * narrow - wide) / 3., (wide - analytic).abs())
    };
    let (analytic, richardson, central_error) = identity(1.);
    let error = (richardson - analytic).abs();
    println!(
        "dF/dU = {richardson:.9} against E_U/U = {analytic:.9}: Richardson error {error:.2e} \
         (relative {:.2e}), central dU = 0.2 error {central_error:.2e}; E_U = {:.6} eV at U = {u0} eV",
        error / analytic,
        z.1
    );
    assert!(analytic > 1e-3, "the shell must carry a signal: {analytic}");
    assert!(error / analytic < 1e-6);
    // Negative control: the energy reported 1 % too large against the production potential is
    // not the integral of V, and the same Richardson test must reject it.
    let (analytic, richardson, _) = identity(1.01);
    let wrong = (richardson - analytic).abs() / analytic;
    println!("E_U reported 1 % high: relative error {wrong:.2e}");
    assert!(wrong > 1e-5, "the negative control must fail the identity");
}

#[test]
#[ignore = "slow: 74 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid -- --ignored --exact the_hybrid_plus_u_energy_is_the_plain_hybrid_plus_the_u_functional_and_both_mixed_sections_close"]
fn the_hybrid_plus_u_energy_is_the_plain_hybrid_plus_the_u_functional_and_both_mixed_sections_close(
) {
    let ctx = context();
    let (setup, mut c) = build(&ctx, &skew_cuh(Mesh::Gamma), Some(CU_D));
    let options = tight();
    let r = solve(&c, &options);
    let e_u = r.hubbard_energy.unwrap();
    assert!(e_u > 1e-3, "the shell must carry a signal: {e_u}");

    // Additivity at one density matrix: the SCF energy is the plain hybrid energy functional of
    // `r.matrices` (the crystal without its table) plus `E_U` of their shell occupations.
    let spec = c.hubbard.take().unwrap();
    let plain = scf::hybrid_state_energy(&c, &r.matrices, options.exxdiv_treatment).unwrap();
    c.hubbard = Some(spec);
    let spec = c.hubbard.as_ref().unwrap();
    let n = spec.occupations(&c, &r.matrices).unwrap();
    let additive = (r.energy - (plain + spec.energy(&c, &n).unwrap())).abs();
    println!("E - (E_HSE06[D] + E_U[n(D)]) = {additive:.2e} Ha, E_U = {e_u:.9} Ha");
    assert!(additive < 1e-12, "{additive:e}");
    assert!((spec.energy(&c, &n).unwrap() - e_u).abs() < 1e-12);

    // The mixed state holds the exchange operators and the +U occupations beside the fields
    // (`solver.rs`, "Past `unit_from`"): both are at their fixed point when the SCF stops. The
    // exchange operator the last iteration diagonalized with is within `tolerance` of the one
    // its output density builds, and the +U operator it used within the density tolerance of the
    // one the output occupations give.
    let last = r.history.last().unwrap();
    let exchange = last
        .exchange_residual
        .expect("a hybrid reports its exchange");
    let report = r.hubbard.as_ref().unwrap();
    let from_output = spec.operators(&c, &n).unwrap();
    let operator_gap = report
        .operators
        .iter()
        .zip(&from_output)
        .map(|(a, b)| (a - b).iter().map(|x| x.norm()).fold(0., f64::max))
        .fold(0., f64::max);
    println!(
        "exchange residual {exchange:.2e}, +U operator gap {operator_gap:.2e}, moment residual \
         {:.2e}",
        last.moment_residual
    );
    assert!(exchange < options.tolerance);
    assert!(last.moment_residual < options.density_tolerance);
    assert!(operator_gap < 1e-8, "{operator_gap:e}");

    // The +U hook carries the operator of the converged bands beside the exchange the provider
    // re-diagonalizes with (`SetupDerivatives::fields`).
    let hook = c.hubbard_hook().expect("an active table gives a hook");
    let nk = c.points.len();
    let state = State {
        bands: vec![(0..nk)
            .map(|k| Bands {
                coefficients: (*r.coefficients[k].matrix(&c.context).unwrap()).clone(),
                eigenvalues: r.eigenvalues[k].clone(),
                occupations: r.occupations[k]
                    .iter()
                    .map(|f| f / c.degeneracy())
                    .collect(),
            })
            .collect()],
    };
    let operators = hook.operators(&state).unwrap();
    let gap = (&operators[0] - &report.operators[0])
        .iter()
        .map(|x| x.norm())
        .fold(0., f64::max);
    println!("hook operator against the SCF operator: {gap:.2e}");
    assert!(gap < 1e-8, "{gap:e}");
    assert!(report.operators[0].iter().any(|x| x.norm() > 1e-4));

    // The consumers the table keeps closed refuse this converged crystal by name: the response
    // of the shell occupations (a hybrid's exchange kernel responds, so chi^0 is not defined),
    // and the Bethe-Salpeter kernel. Its force and stress are
    // `periodic_hubbard_hybrid_forces_and_stress.rs`.
    names(
        &message(PeriodicProbe::new(&c, &r).err().expect("must refuse")),
        "hubbard_response",
    );
    names(
        &message(sum_over_states_chi0(&c, &r).err().expect("must refuse")),
        "hubbard_response",
    );
    let sampler = Sampler::new(&c, &r, &setup).unwrap();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let request = bse::Request::new(Kernel::Bse, bse::Spin::Singlet);
    names(
        &message(
            bse::operator(&sampler, &mesh, &request)
                .err()
                .expect("must refuse"),
        ),
        "excited states",
    );
}

/// The levels of `H(k)` rebuilt at every listed point of `c` from the converged `r`, with the
/// exchange `K(k)` and the +U operator each kept or dropped: `(both, no +U, no K)`.
fn rebuilt_levels(c: &Crystal, r: &PeriodicResult) -> Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = c.grid.index.points();
    c.points
        .iter()
        .map(|point| {
            let exchange = c
                .hybrid_exchange_at_k(&r.matrices, point, 0, r.options.exxdiv_treatment)
                .unwrap();
            let operator = &r.hubbard.as_ref().unwrap().operators[0];
            let levels = |hubbard, exchange| {
                diagonalize_with_exchange(
                    c,
                    point,
                    &r.potential.as_slice()[..n],
                    r.moment_potential.as_slice(),
                    None,
                    hubbard,
                    exchange,
                )
                .unwrap()
                .0
                .iter()
                .map(|e| e + c.reference)
                .collect::<Vec<f64>>()
            };
            (
                levels(Some(operator), Some(&exchange)),
                levels(None, Some(&exchange)),
                levels(Some(operator), None),
            )
        })
        .collect()
}

#[test]
#[ignore = "slow: 30 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid -- --ignored --exact bands_the_berry_frame_and_the_wannier_frame_rebuild_the_hybrid_plus_u_hamiltonian"]
fn bands_the_berry_frame_and_the_wannier_frame_rebuild_the_hybrid_plus_u_hamiltonian() {
    let ctx = context();
    let cell = skew_cuh(Mesh::Gamma);
    let (setup, c) = build(&ctx, &cell, Some(CU_D));
    let r = solve(&c, &tight());
    let m = c.bands();
    let fractional: Vec<_> = c.points.iter().map(|p| p.fractional).collect();

    // `bands_at` at the SCF k-points.
    let off_mesh = bands_at(&c, &setup, &r, &fractional).unwrap();
    let mut worst = 0f64;
    for (k, levels) in r.eigenvalues.iter().enumerate() {
        worst = worst.max(spread(&off_mesh.eigenvalues[k * m..(k + 1) * m], levels));
    }
    println!("bands_at against the SCF levels: {worst:.2e} Ha");
    assert!(worst < 1e-9, "{worst:e}");

    // The Berry and Wannier frame (`Frame::from_point`, one frame for both) at every SCF point.
    let all: Vec<usize> = (0..m).collect();
    for (k, point) in c.points.iter().enumerate() {
        let frame = Frame::from_point(&c, &r, point, 0, &all).unwrap();
        let gap = spread(frame.levels.as_slice(), &r.eigenvalues[k]);
        println!("frame at k = {k}: {gap:.2e} Ha");
        assert!(gap < 1e-9, "{gap:e}");
    }

    // The controls: a frame with the exchange but without the +U operator, or with the +U
    // operator but without the exchange, is another Hamiltonian and misses by more than 1e-6 Ha.
    for (k, (both, no_u, no_k)) in rebuilt_levels(&c, &r).iter().enumerate() {
        let (rebuilt, without_u, without_k) = (
            spread(both, &r.eigenvalues[k]),
            spread(no_u, &r.eigenvalues[k]),
            spread(no_k, &r.eigenvalues[k]),
        );
        println!(
            "k = {k}: rebuilt {rebuilt:.2e}, without +U {without_u:.2e}, without K {without_k:.2e}"
        );
        assert!(rebuilt < 1e-9);
        assert!(without_u > 1e-6, "{without_u:e}");
        assert!(without_k > 1e-6, "{without_k:e}");
    }
}

/// The matching listed point of `whole` for each of `half`'s: the same fractional coordinates
/// modulo the reciprocal lattice, or their opposite (`-k` has the conjugate states and the same
/// levels).
fn matching(whole: &Crystal, half: &Crystal) -> Vec<usize> {
    let same = |a: [f64; 3], b: [f64; 3], sign: f64| {
        (0..3).all(|i| {
            let d = a[i] - sign * b[i];
            (d - d.round()).abs() < 1e-9
        })
    };
    half.points
        .iter()
        .map(|p| {
            whole
                .points
                .iter()
                .position(|q| {
                    same(p.fractional, q.fractional, 1.) || same(p.fractional, q.fractional, -1.)
                })
                .expect("the half's points are mesh points")
        })
        .collect()
}

#[test]
#[ignore = "slow: 195 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid -- --ignored --exact a_time_reversal_halved_mesh_gives_the_whole_mesh_hybrid_plus_u_state"]
fn a_time_reversal_halved_mesh_gives_the_whole_mesh_hybrid_plus_u_state() {
    let ctx = context();
    let options = tight();
    let (_, whole_crystal) = build(&ctx, &skew_cuh(Mesh::Whole), Some(CU_D));
    // The route `Mandacaru` takes: the setup halves the mesh itself, by time reversal alone.
    let (setup, half_crystal) = build(&ctx, &skew_cuh(Mesh::Reduced), Some(CU_D));
    assert_eq!(whole_crystal.points.len(), 3);
    assert_eq!(half_crystal.points.len(), 2);
    assert!(half_crystal.permutations.is_empty());
    let whole = solve(&whole_crystal, &options);
    let half = solve(&half_crystal, &options);
    let gap = (whole.free_energy - half.free_energy).abs();
    let mut levels = 0f64;
    for (k, w) in matching(&whole_crystal, &half_crystal)
        .into_iter()
        .enumerate()
    {
        levels = levels.max(spread(&half.eigenvalues[k], &whole.eigenvalues[w]));
    }
    let e_u = (whole.hubbard_energy.unwrap() - half.hubbard_energy.unwrap()).abs();
    println!(
        "whole {} iterations, half {} iterations: F {gap:.2e} Ha, levels {levels:.2e} Ha, E_U \
         {e_u:.2e} Ha (E_U = {:.9} Ha)",
        whole.history.len(),
        half.history.len(),
        half.hubbard_energy.unwrap()
    );
    // What the completion over time reversal changes in the half's shell occupations (the points
    // listed without their `-k` stand for both).
    let spec = half_crystal.hubbard.as_ref().unwrap();
    let raw = spec.raw_occupations(&half_crystal, &half.matrices).unwrap();
    let completed = spec.occupations(&half_crystal, &half.matrices).unwrap();
    let completion = raw
        .iter()
        .zip(&completed)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(a, b)| (a - b).norm())
        .fold(0., f64::max);
    println!("the time-reversal completion moves the half's occupations by {completion:.2e}");
    assert!(half.hubbard_energy.unwrap() > 1e-3);
    assert!(gap < 1e-10, "{gap:e}");
    assert!(levels < 1e-9, "{levels:e}");
    assert!(e_u < 1e-10, "{e_u:e}");
    // The post-processing frame of the half: `bands_at` at its listed points.
    let m = half_crystal.bands();
    let fractional: Vec<_> = half_crystal.points.iter().map(|p| p.fractional).collect();
    let off_mesh = bands_at(&half_crystal, &setup, &half, &fractional).unwrap();
    let mut worst = 0f64;
    for (k, listed) in half.eigenvalues.iter().enumerate() {
        worst = worst.max(spread(&off_mesh.eigenvalues[k * m..(k + 1) * m], listed));
    }
    println!("bands_at on the halved mesh against its SCF levels: {worst:.2e} Ha");
    assert!(worst < 1e-9, "{worst:e}");
}

#[test]
#[ignore = "slow: 58 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid -- --ignored --exact a_saved_hybrid_plus_u_crystal_reloads_to_the_same_energy_to_the_bit"]
fn a_saved_hybrid_plus_u_crystal_reloads_to_the_same_energy_to_the_bit() {
    let ctx = context();
    let options = tight();
    let (_, c) = build(&ctx, &skew_cuh(Mesh::Gamma), Some(CU_D));
    let first = solve(&c, &options);
    let path = std::env::temp_dir().join(format!("mandacaru-hybrid-u-{}.json", std::process::id()));
    c.save(path.to_str().unwrap()).unwrap();
    let again = Crystal::load(&ctx, path.to_str().unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(again.hubbard, c.hubbard);
    assert_eq!(again.functional, "hse06");
    // The reloaded crystal meets the scope the setup checked: one unpolarized block on the whole
    // mesh, with its table and its spheres.
    assert_eq!(
        (again.spins, again.spinor, again.points.len()),
        (1, false, 1)
    );
    assert!(again.permutations.is_empty());
    assert!(again.screened_exchange().unwrap().is_some());
    assert!(again.hubbard_hook().is_some());
    let reloaded = solve(&again, &options);
    println!(
        "{} and {} iterations, free energy bits differ in {:#x} (xor), E_U {:.9} Ha",
        first.history.len(),
        reloaded.history.len(),
        first.free_energy.to_bits() ^ reloaded.free_energy.to_bits(),
        first.hubbard_energy.unwrap()
    );
    assert_eq!(first.free_energy.to_bits(), reloaded.free_energy.to_bits());
    assert_eq!(first.energy.to_bits(), reloaded.energy.to_bits());
    assert_eq!(first.history.len(), reloaded.history.len());
    assert_eq!(level_bits(&first), level_bits(&reloaded));
    assert_eq!(first.hubbard_energy, reloaded.hubbard_energy);
}

fn message(error: Error) -> String {
    match error {
        Error::Unsupported(m) => m,
        other => panic!("expected Error::Unsupported, got {other:?}"),
    }
}

/// `create_setup` of `cell` on HSE06 with the Cu 3d request, to its error.
fn refusal(cell: &Cell) -> String {
    let ctx = context();
    let (input, datasets) =
        periodic_hubbard_hybrid_support::input(&ctx, cell, "hse06", Some(CU_D), [2, 2, 1]);
    message(
        mandacaru_core::periodic::setup::parse::create_setup(&ctx, input, datasets)
            .err()
            .expect("the setup must refuse"),
    )
}

fn names(m: &str, cause: &str) {
    assert!(
        m.contains("hubbard_u") && m.contains("hybrid functional 'hse06'") && m.contains(cause),
        "{m}"
    );
}

#[test]
fn the_setup_refuses_by_name_what_the_hybrid_plus_u_gates_leave_out() {
    // Two spin channels, asked for or implied by a moment.
    let mut cell = skew_cuh(Mesh::Gamma);
    cell.spin = true;
    names(&refusal(&cell), "two spin channels");
    let mut cell = skew_cuh(Mesh::Gamma);
    cell.moments = [1., 0.];
    names(&refusal(&cell), "two spin channels");
    // A spinor crystal.
    let mut cell = skew_cuh(Mesh::Gamma);
    cell.library = "pbe-fr";
    cell.spinor = true;
    names(&refusal(&cell), "spinor");
    // A mesh the space group reduces beyond time reversal: the same cell takes the setup with
    // `symmetry = false` (the whole mesh), which is the control that the refusal is the reduction.
    let mut cell = axial_cuh();
    names(&refusal(&cell), "beyond time reversal");
    cell.symmetry = false;
    let ctx = context();
    let (input, datasets) =
        periodic_hubbard_hybrid_support::input(&ctx, &cell, "hse06", Some(CU_D), [2, 2, 1]);
    let setup =
        mandacaru_core::periodic::setup::parse::create_setup(&ctx, input, datasets).unwrap();
    assert_eq!(setup.kpoints_frac.len(), 4);
}

/// The snapshot of `cell` on `functional` with the Cu 3d request (no SCF) as JSON, to edit.
fn snapshot(cell: &Cell, functional: &str, size: [usize; 3]) -> (serde_json::Value, Crystal) {
    let ctx = context();
    let (_, c) = build_on(&ctx, cell, functional, Some(CU_D), size);
    let path = std::env::temp_dir().join(format!(
        "mandacaru-hybrid-u-scope-{}.json",
        std::process::id()
    ));
    c.save(path.to_str().unwrap()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    (serde_json::from_str(&text).unwrap(), c)
}

#[test]
#[ignore = "slow: 26 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid -- --ignored --exact the_snapshot_loader_meets_the_scope_of_the_setup"]
fn the_snapshot_loader_meets_the_scope_of_the_setup() {
    let ctx = context();
    let load = |value: &serde_json::Value| Crystal::from_json(&ctx, &value.to_string());
    // The halved mesh of a hybrid + U crystal loads: the setup accepted it.
    let (value, _) = snapshot(&skew_cuh(Mesh::Reduced), "hse06", [3, 1, 1]);
    let loaded = load(&value).expect("a time-reversal half is in scope");
    assert_eq!(loaded.points.len(), 2);
    // Two spin channels in the snapshot, with the table and the hybrid, are refused by name
    // before the arrays are read against them.
    let mut edited = value.clone();
    edited["spins"] = 2.into();
    names(
        &message(load(&edited).err().expect("must refuse")),
        "two spin channels",
    );
    // The request is what is checked, not U: a snapshot without its table is a plain hybrid.
    let mut edited = value;
    edited.as_object_mut().unwrap().remove("hubbard");
    edited["spins"] = 1.into();
    assert!(load(&edited).is_ok());
    // A real reduced mesh: the axial cell on PBE + U keeps C4v on a 2 x 2 x 1 mesh (its node
    // permutations and its operations are the setup's own); the snapshot with its functional
    // changed to the hybrid is refused by name, the table being the one the setup never builds.
    let (mut value, reduced) = snapshot(&axial_cuh(), "pbe", [2, 2, 1]);
    assert!(reduced.permutations.len() > 1 && reduced.points.len() > 1);
    load(&value).expect("the semilocal reduced mesh loads");
    value["functional"] = "hse06".into();
    names(
        &message(load(&value).err().expect("must refuse")),
        "beyond time reversal",
    );
}
