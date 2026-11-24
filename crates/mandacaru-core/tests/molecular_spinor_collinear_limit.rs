//! RD3.17c, RD3.17d, RD3.24: the collinear limit of the spinor functionals (PBE, PBE+rVV10 and
//! HSE06 on the noncollinear gradient reduction, HSE06's spheres included; r2SCAN on its own frame
//! of `zeta` and `eta`).
//!
//! A converged unrestricted (collinear) state of Au-Be (`pbe-sr`, no spin-orbit term) embedded as
//! `diag(D_up, D_dn)` is a stationary spinor state whose magnetization is `m = (0, 0, n_up - n_dn)`.
//! The spin density changes sign on the grid (the negative lobe is 0.6 percent of the positive one
//! for PBE) and, once the up density is turned by `exp(t A)`, inside the gold sphere (ten sign
//! changes at `t = 0.05`), so the magnetization has nodes: the places where a local frame
//! `n_pm = (n +- |m|) / 2` and a signed projection `n_pm = (n +- s) / 2` differ. The spinor
//! functional must reduce to the unrestricted one for a collinear state, nodes included, so the
//! spinor energy and the analytic spinor gradient of the embedded state equal the unrestricted
//! ones to round-off. The gradient of every term is printed next to its unrestricted counterpart,
//! so a miss is attributed to the grid or to the spheres.
//!
//! PBE has no vector term in the spheres (its sphere terms are frozen and linear in the charge), so
//! it tests the grid alone; HSE06 adds the spheres' non-collinear polarization of the short-range
//! exchange (`paw::screened_polarization::vector`), which takes the SAME function of the Pauli
//! fields as the grid, on the radial fields of each sphere (RD3.24 NC-3; RD3.17d had the grid's
//! one spin axis there and RD3.17c the pointwise `|m(r)|`).
//!
//! Measured, spinor minus unrestricted. RD3.17c, one spin axis on the grid and `|m(r)|` in the
//! spheres: PBE energy 0 and 1.7e-13 Ha off the solution (`t = 0.05`) and 1.1e-13 (`t = 0.3`),
//! gradient 3.1e-14 Ha/Bohr; HSE06 energy 2.6e-13 Ha, gradient 1.2e-12, off the solution 4.7e-10
//! (`t = 0.05`, where the sphere's magnetization changes sign ten times: the spheres' `|m|` against
//! the grid's axis) and 2.0e-13 (`t = 0.3`). RD3.17d, the spheres on the grid's axis, 2026-11-22:
//! HSE06 energy 2.3e-13 Ha, gradient 3.6e-14 Ha/Bohr, off the solution 5.7e-14 (`t = 0.05`) and
//! 2.0e-13 (`t = 0.3`), 191 s: the 4.7e-10 was the spheres' `|m|`. The local frame of the commit
//! before RD3.17b: PBE energy 1.6e-5 Ha, `(1 - D) F D` 1.3e-3 at the stationary unrestricted
//! state, so the spinor gradient refused it by name, and 3.1e-5 and 2.6e-4 off the solution;
//! HSE06 5.4e-6, 9.4e-4, 1.7e-5 and 1.2e-4.
//!
//! RD3.17d, the other two (2026-11-22). PBE+rVV10 (one axis): energy 8.5e-14 Ha, gradient 4.0e-14
//! Ha/Bohr, off the solution 1.4e-13 and 0. r2SCAN (the local cone frame of the meta-GGA, kept):
//! it does NOT miss the collinear limit that HEAD's PBE missed: energy 8.5e-14 Ha, total gradient
//! 4.0e-13 Ha/Bohr, off the solution 8.5e-14 and 0 (the frame of `zeta` and `eta` follows `tau_vec`
//! where `m` passes through zero). The printed terms `xc/basis`, `xc/tau_basis` and
//! `xc/gradient_basis` differ from the unrestricted ones by 3e-3 to 6e-3 each, since the spinor
//! path puts the magnetization channels' share in `xc/magnetization_basis`; the total is the
//! gate.
//!
//! RD3.24, NC-2 (2026-11-24): PBE and PBE+rVV10 take the noncollinear gradient reduction on the
//! Pauli channels (`models::noncollinear_xc`), no frame and no axis. Spinor minus unrestricted,
//! PBE: energy 3.4e-13 Ha, off the solution 8.2e-13 (`t = 0.05`) and 4.3e-13 (`t = 0.3`), gradient
//! 4.5e-14 Ha/Bohr, `(1 - D) F D` 1.6e-13 (the local frame of HEAD: 1.3e-3), the cone probe
//! `|dF| / e` flat from `e = 1e-4` to `1e-8` to 1e-3 in three channels. PBE+rVV10: energy 7.1e-13,
//! off the solution 1.45e-12 (above the 1e-12 gate, a miss) and 7.7e-13, gradient 1.3e-14,
//! `(1 - D) F D` 1.7e-13. The 1e-12 gate is asserted for both; HSE06 and r2SCAN keep 1e-10 until
//! their own packages.
//!
//! RD3.24, NC-2b (2026-11-24): the 1.45e-12 is not the gradient reduction's, and not rVV10's. On the
//! same matrices the LDA energy (the gradient-free path, the engine's value bit for bit) misses by
//! -1.421e-12 (PBE -1.421e-12, PBE+rVV10 -1.450e-12), and the axis frame of HEAD gives -1.450e-12
//! to the digit: the miss is the non-exchange-correlation terms of the restricted evaluation of the
//! charge against the two-spin one, summed in another order (50 ulp of 137 Ha), and is zero for
//! equal spins. The test therefore also asserts the miss beyond the LDA miss of the same matrices
//! (`lda_miss`), which cancels that common mode: at most 5.7e-14 (two ulp) for PBE and 2.8e-14 (one
//! ulp) for PBE+rVV10. The transverse-direction gate G8 (ii) (`m_x`, odd part and even part at
//! `e = 1e-4` and `1e-5`) is asserted: odd 0, even ratio 99.7 (PBE) and 100.3 (PBE+rVV10).
//!
//! RD3.24, NC-2c (2026-11-24): the common mode is gone. It was the PAW pair terms of the energy:
//! the restricted evaluation summed each leaf's moment `tr(D L)` as `2 tr(D/2 L)` and the
//! two-spin one as `tr(D_up L) + tr(D_dn L)`, and a moment (50.3 for the largest leaf) cancels to
//! 1e-13 of its terms (the two orders differ by 1.5e-13 in it, 4.5e-13 in that leaf's energy,
//! 7.7e-13 over the leaves at `t = 0.05`); the one-body trace differed by 8.5e-14. `dft::evaluate`
//! now contracts the charge matrix `D_up + D_dn` (a restricted `D` doubled, an exact scaling)
//! once with the one-body operator and with every leaf, so both evaluations sum the same numbers
//! in the same order. Spinor minus unrestricted: PBE 0, 5.7e-14, 0 (solution, `t = 0.05`,
//! `t = 0.3`), PBE+rVV10 2.8e-14, 0, 2.8e-14; the LDA twin of the same matrices (printed as `lda
//! twin`) is 0, 2.8e-14, 0 on the PBE state and 0, 0, 2.8e-14 on the PBE+rVV10 one: two ulp of
//! the 137 Ha at most, the grid's own density sum. The restricted side did not move (an exact
//! scaling by two), so the unrestricted energy moved by the former miss, up to 1.45e-12 Ha.
//!
//! RD3.24, NC-3 (2026-11-24): HSE06 takes the reduction on the grid and in the spheres, and the one
//! spin axis is gone. Spinor minus unrestricted, HSE06: energy 1.4e-13 Ha, off the solution
//! 1.1e-13 (`t = 0.05`, ten sign changes of `m` in the gold sphere; 4.7e-10 with `|m(r)|` in the
//! spheres) and 0 (`t = 0.3`), gradient 1.2e-13 Ha/Bohr (the spheres' `hybrid_polarization` term
//! 3.9e-16), `(1 - D) F D` 2.8e-13, the cone probe `|dF| / e` flat to 1.0002 in the charge, 0.9999
//! in `m_x` and 0.9994 in `m_z` from `e = 1e-4` to `1e-8`, the transverse even part falling as
//! `e^2` (ratio 99.7), the odd part 0. PBE and PBE+rVV10 reproduce the digits of NC-2c. The test
//! takes 366 s, 144 s of them the probes above; `timed` prints each Fock build (10.2 s for the
//! first, 9.9 s and 8.6 s for the turned states; 8.8, 10.1 and 10.7 s with the grid's one spin
//! axis, at a higher machine load). Not run for HSE06: the cone probe on the stalled spin-orbit
//! state of RD3.17b (NC-2b ran it for PBE; the converged Au-Be spin-orbit SCF of
//! `molecular_spin_orbit.rs` is the evidence there).
use mandacaru_core::{
    molecular::{spinor_dft::spinor_response, ScfOptions},
    paw::molecular::Arrays,
    Context,
};
use nalgebra::DMatrix;
use num_complex::Complex64 as C64;

mod paw_molecular_support;

/// Two exponents per l (s, p, d): 18 functions per atom.
fn double_shells() -> Vec<(usize, Vec<f64>, Vec<f64>)> {
    let radii: Vec<f64> = (0..=350).map(|k| 0.02 * k as f64).collect();
    let mut out = Vec::new();
    for l in 0..=2usize {
        for exponent in [1.1, 0.45] {
            let values = radii
                .iter()
                .map(|&r| {
                    let cut = if r >= 7. {
                        0.
                    } else {
                        (1. - (r / 7.).powi(2)).powi(3)
                    };
                    r.powi(l as i32) * (-exponent * r).exp() * cut
                })
                .collect();
            out.push((l, radii.clone(), values));
        }
    }
    out
}

/// A fixed Hermitian pattern (`m x m`).
fn hermitian_pattern(m: usize) -> DMatrix<C64> {
    DMatrix::from_fn(m, m, |i, j| {
        let value = (((i.min(j)) * 7 + (i.max(j)) * 3 + 2) % 11) as f64 / 11. - 0.5;
        C64::new(value, 0.)
    })
}

/// The `2m x 2m` Hermitian matrix whose Pauli component `a` is `2 v` and the others zero.
fn pauli(m: usize, a: usize, v: &DMatrix<C64>) -> DMatrix<C64> {
    let mut out = DMatrix::<C64>::zeros(2 * m, 2 * m);
    for i in 0..m {
        for j in 0..m {
            let x = v[(i, j)];
            match a {
                0 => {
                    out[(i, j)] += x;
                    out[(m + i, m + j)] += x;
                }
                1 => {
                    out[(i, m + j)] += x;
                    out[(m + i, j)] += x;
                }
                2 => {
                    out[(i, m + j)] -= C64::i() * x;
                    out[(m + i, j)] += C64::i() * x;
                }
                _ => {
                    out[(i, j)] += x;
                    out[(m + i, m + j)] -= x;
                }
            }
        }
    }
    out
}

/// `exp(t A)` of an anti-Hermitian `A`, through the eigenvectors of the Hermitian `-i A`.
fn unitary(a: &DMatrix<C64>, t: f64) -> DMatrix<C64> {
    let h = a * C64::new(0., -1.);
    let h = (&h + h.adjoint()) * C64::new(0.5, 0.);
    let (values, vectors) = mandacaru_core::math::linalg::eigen(h).unwrap();
    let phases = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
        values.len(),
        values.iter().map(|v| C64::from_polar(1., t * v)),
    ));
    &vectors * phases * vectors.adjoint()
}

/// Runs `f` and prints its wall time (one Fock build or one energy, warm after the first).
fn timed<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let clock = std::time::Instant::now();
    let value = f();
    eprintln!("timing {label}: {:.2} s", clock.elapsed().as_secs_f64());
    value
}

/// The embedded UKS state of Au-Be against the unrestricted energy and gradient.
fn collinear_limit(functional: &str) {
    use paw_molecular_support::{dataset, molecule_with};
    let ctx = Context::new(Some(2), 1536 << 20).unwrap();
    {
        let root = std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap());
        let file = |e: &str| {
            root.join("pbe-sr")
                .join(format!("{e}.parquet"))
                .to_string_lossy()
                .into_owned()
        };
        let positions = [[0.07, -0.04, 0.05], [0.12, 0.09, 4.35]];
        let base = molecule_with(
            &ctx,
            &[79, 4],
            &positions,
            14.,
            0.5,
            (
                vec![
                    serde_json::json!({ "file": file("Au") }),
                    serde_json::json!({ "file": file("Be") }),
                ],
                vec![0, 1],
                Arrays::new(),
            ),
            "raw",
            &double_shells(),
            &[],
        );
        let electrons = (dataset::read(&ctx, "pbe-sr", "Au").valence_charge
            + dataset::read(&ctx, "pbe-sr", "Be").valence_charge)
            .round() as usize;
        let options = ScfOptions {
            tolerance: 1e-11,
            max_iterations: 600,
            ..Default::default()
        };
        let uks = base
            .kohn_sham(
                functional,
                [electrons.div_ceil(2), electrons / 2],
                true,
                &options,
            )
            .unwrap();
        assert!(uks.converged, "the UKS {functional} SCF did not converge");
        let m = base.m();
        let mut d = DMatrix::<C64>::zeros(2 * m, 2 * m);
        d.view_mut((0, 0), (m, m)).copy_from(&uks.densities[0]);
        d.view_mut((m, m), (m, m)).copy_from(&uks.densities[1]);
        // The spin density matrix: indefinite, so the magnetization can take both signs.
        let spin = (&uks.densities[0] - &uks.densities[1]).map(|v| v.re);
        let (values, _) = mandacaru_core::math::linalg::real_eigen(spin).unwrap();
        let (lowest, highest) = (values[0], values[values.len() - 1]);
        let embedded = timed("spinor_response of the embedded state (first call)", || {
            spinor_response(&base, &d, functional, None).unwrap()
        });
        let energy_gap = (embedded.energy - uks.electronic_energy).abs();
        let again = base.kohn_sham_energy(functional, &uks.densities).unwrap();
        // The embedded state is stationary for the spinor functional only if that functional is
        // the unrestricted one on a collinear state: `(1 - D) F D` is the residual.
        let projector = DMatrix::<C64>::identity(2 * m, 2 * m) - &d;
        let stationarity = (projector * &embedded.fock * &d)
            .iter()
            .fold(0f64, |a, v| a.max(v.norm()));
        eprintln!(
            "Au-Be pbe-sr {functional}: embedded spinor energy {:.12} UKS {:.12} (kohn_sham_energy {again:.12}), \
             difference {energy_gap:.3e} Ha; (1 - D) F D {stationarity:.3e}",
            embedded.energy, uks.electronic_energy
        );
        // Off the SCF solution: the up density turned by `exp(t A)` (`A` real antisymmetric) is
        // another positive semidefinite state with the same charge in each spin, whose spin density
        // changes sign inside the spheres and on the grid. No gradient is asked there (it is not
        // stationary), only the energy: the spinor functional on `diag(U D_up U^T, D_dn)` is the
        // unrestricted one on that pair. (A symmetric shift moved between the spins does not do:
        // it makes a spin density negative in the tails, where the unrestricted engine clamps each
        // spin and the spinor one the total charge.)
        let generator = DMatrix::<C64>::from_fn(m, m, |i, j| {
            let value = (((i.min(j)) * 5 + (i.max(j)) * 3 + 1) % 7) as f64 / 7. - 0.5;
            C64::new(
                if i < j {
                    value
                } else if i > j {
                    -value
                } else {
                    0.
                },
                0.,
            )
        });
        let mut off_solution = 0f64;
        // The common mode of the energy miss: what the grid's density sum leaves (one ulp of the
        // 137 Ha total; before NC-2c the pair terms added 1.4e-12 at `t = 0.05`) is the same for
        // every functional and for the axis frame, so the gradient reduction's own miss is the
        // miss minus the LDA miss on the same matrices (the LDA energy is the engine's, bit for bit).
        let lda_miss = |spinor_density: &DMatrix<C64>, pair: &[DMatrix<C64>]| -> f64 {
            let miss = spinor_response(&base, spinor_density, "lda", None)
                .unwrap()
                .energy
                - base.kohn_sham_energy("lda", pair).unwrap();
            eprintln!("Au-Be pbe-sr lda twin (spinor - UKS), same matrices: {miss:+.3e} Ha");
            miss
        };
        let mut common_mode: Option<Vec<(f64, f64)>> = matches!(functional, "pbe" | "pbe+rvv10")
            .then(|| vec![((embedded.energy - again) - lda_miss(&d, &uks.densities), 0.)]);
        for t in [0.05, 0.3] {
            let turn = unitary(&generator, t);
            let up = &turn * &uks.densities[0] * turn.adjoint();
            let down = uks.densities[1].clone();
            let mut moved = DMatrix::<C64>::zeros(2 * m, 2 * m);
            moved.view_mut((0, 0), (m, m)).copy_from(&up);
            moved.view_mut((m, m), (m, m)).copy_from(&down);
            let spinor_energy = timed(&format!("spinor_response at t = {t}"), || {
                spinor_response(&base, &moved, functional, None)
                    .unwrap()
                    .energy
            });
            let unrestricted = base
                .kohn_sham_energy(functional, &[up.clone(), down.clone()])
                .unwrap();
            eprintln!(
                "Au-Be pbe-sr {functional}, up density turned by exp(t A), t = {t}: spinor {spinor_energy:.12} \
                 UKS {unrestricted:.12}, difference {:.3e} Ha",
                (spinor_energy - unrestricted).abs()
            );
            off_solution = off_solution.max((spinor_energy - unrestricted).abs());
            if let Some(common) = &mut common_mode {
                common.push((
                    (spinor_energy - unrestricted) - lda_miss(&moved, &[up, down]),
                    t,
                ));
            }
        }
        let spinor = match base.spinor_gradient_of(&d, functional, embedded.energy) {
            Ok(gradient) => gradient,
            Err(refusal) => {
                panic!("{functional}: the spinor gradient of the embedded state refuses: {refusal}")
            }
        };
        let collinear = base.gradient(&uks).unwrap();
        let mut gap = 0f64;
        for k in 0..6 {
            gap = gap.max((spinor.total.as_slice()[k] - collinear.total.as_slice()[k]).abs());
        }
        let largest = collinear
            .total
            .as_slice()
            .iter()
            .fold(0f64, |a, v| a.max(v.abs()));
        for (name, values) in &spinor.terms {
            let scalar = collinear
                .terms
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, b)| b.as_slice());
            let miss = scalar.map(|s| {
                values
                    .as_slice()
                    .iter()
                    .zip(s)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f64, f64::max)
            });
            eprintln!("  {functional} gradient term {name}: spinor - UKS {miss:?}");
        }
        eprintln!(
            "Au-Be pbe-sr {functional} ({electrons} e, UKS {} iterations, converged {}): spin matrix eigenvalues {lowest:+.3e} .. {highest:+.3e}; \
             embedded spinor energy {:.12} UKS {:.12} (kohn_sham_energy {again:.12}), difference {energy_gap:.3e} Ha; \
             spinor - UKS gradient max {gap:.3e} (largest {largest:.3e}) Ha/Bohr",
            uks.iterations.len(),
            uks.converged,
            embedded.energy,
            uks.electronic_energy
        );
        assert!(
            lowest < -1e-3 && highest > 1e-3,
            "the spin matrix is semidefinite: the magnetization has one sign"
        );
        if let Some(common) = &common_mode {
            let worst = common.iter().fold(0f64, |a, (v, _)| a.max(v.abs()));
            eprintln!(
                "{functional}: miss beyond the LDA miss of the same matrices (solution, t = 0.05, t = 0.3) {:?}",
                common
                    .iter()
                    .map(|(v, t)| format!("t={t}: {v:+.3e}"))
                    .collect::<Vec<_>>()
            );
            assert!(
                worst < 1e-13,
                "the gradient reduction's own energy miss: {worst:e}"
            );
        }
        // The noncollinear gradient reduction (LDA, PBE, PBE+rVV10, and HSE06 with its spheres) is
        // exact for a collinear state to round-off; r2SCAN keeps its frame and the looser gate.
        let reduction = matches!(functional, "pbe" | "pbe+rvv10" | "hse06");
        let limit = if reduction { 1e-12 } else { 1e-10 };
        let probes = std::time::Instant::now();
        if reduction {
            assert!(
                stationarity < 1e-9,
                "(1 - D) F D of the embedded state: {stationarity:e}"
            );
            // The cone probe: the exchange-correlation response `|F(D + e dD) - F(D)| / e` to a
            // unit change in one Pauli channel is flat from `e = 1e-4` to `1e-8` (the local frame
            // grew 16 to 20 fold, the projected one 36 fold on the stalled spin-orbit state).
            for channel in [0, 1, 3] {
                let direction = pauli(m, channel, &hermitian_pattern(m));
                let size = direction.norm();
                let direction = direction * C64::new(1. / size, 0.);
                let response = |e: f64| {
                    let moved = &d + &direction * C64::new(e, 0.);
                    let fock = spinor_response(&base, &moved, functional, None)
                        .unwrap()
                        .fock;
                    (fock - &embedded.fock).norm() / e
                };
                let (coarse, fine) = (response(1e-4), response(1e-8));
                eprintln!("{functional} channel {channel}: |dF|/e {coarse:.6e} at 1e-4, {fine:.6e} at 1e-8");
                assert!(
                    fine < 1.1 * coarse,
                    "channel {channel}: {coarse:e} -> {fine:e}"
                );
            }
            // G8 (ii), the energy along a transverse direction (`m_x`, the state's magnetization
            // is along z): the odd part `E(+e) - E(-e)` is zero (the energy is invariant under a
            // half turn about z) and the even part `E(+e) + E(-e) - 2 E(0)` falls as `e^2`, where a
            // cone would make it fall as `|e|` (a ratio of 10 between `1e-4` and `1e-5`).
            {
                let direction = pauli(m, 1, &hermitian_pattern(m));
                let size = direction.norm();
                let direction = direction * C64::new(1. / size, 0.);
                let energy = |e: f64| {
                    spinor_response(
                        &base,
                        &(&d + &direction * C64::new(e, 0.)),
                        functional,
                        None,
                    )
                    .unwrap()
                    .energy
                };
                let parts = [1e-4, 1e-5].map(|e| {
                    let (plus, minus) = (energy(e), energy(-e));
                    (plus - minus, plus + minus - 2. * embedded.energy)
                });
                let ratio = parts[0].1 / parts[1].1;
                eprintln!(
                    "{functional} transverse m_x: odd part {:+.3e} at 1e-4, {:+.3e} at 1e-5; even part {:+.6e} at 1e-4, {:+.6e} at 1e-5 (ratio {ratio:.3})",
                    parts[0].0, parts[1].0, parts[0].1, parts[1].1
                );
                assert!(
                    parts.iter().all(|(odd, _)| odd.abs() < 1e-9),
                    "the energy is not even in a transverse direction: {parts:?}"
                );
                assert!(
                    (ratio - 100.).abs() < 10.,
                    "the even part does not fall as e^2: ratio {ratio} ({parts:?})"
                );
            }
        }
        eprintln!(
            "timing the stationarity, cone and transverse probes (G8): {:.1} s",
            probes.elapsed().as_secs_f64()
        );
        assert!(
            energy_gap < limit,
            "{} vs {}",
            embedded.energy,
            uks.electronic_energy
        );
        assert!(
            largest > 1e-2 && gap < limit,
            "spinor {:?} vs UKS {:?}",
            spinor.total.as_slice(),
            collinear.total.as_slice()
        );
        assert!(
            off_solution < limit,
            "off the SCF solution the spinor energy differs from the unrestricted one by {off_solution:e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 50 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_collinear_limit -- --ignored --exact --nocapture an_embedded_collinear_pbe_state_has_the_unrestricted_energy_and_gradient"]
fn an_embedded_collinear_pbe_state_has_the_unrestricted_energy_and_gradient() {
    collinear_limit("pbe");
}

#[test]
#[ignore = "slow: 366 s (measured 2026-11-24: 221 s of the collinear limit and 144 s of the stationarity, cone and transverse probes; 191 s on 2026-11-22 without the probes); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_collinear_limit -- --ignored --exact --nocapture an_embedded_collinear_hse06_state_has_the_unrestricted_energy_and_gradient"]
fn an_embedded_collinear_hse06_state_has_the_unrestricted_energy_and_gradient() {
    collinear_limit("hse06");
}

#[test]
#[ignore = "slow: 42 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_collinear_limit -- --ignored --exact --nocapture an_embedded_collinear_pbe_rvv10_state_has_the_unrestricted_energy_and_gradient"]
fn an_embedded_collinear_pbe_rvv10_state_has_the_unrestricted_energy_and_gradient() {
    collinear_limit("pbe+rvv10");
}

#[test]
#[ignore = "slow: 85 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_collinear_limit -- --ignored --exact --nocapture an_embedded_collinear_r2scan_state_has_the_unrestricted_energy_and_gradient"]
fn an_embedded_collinear_r2scan_state_has_the_unrestricted_energy_and_gradient() {
    collinear_limit("r2scan");
}
