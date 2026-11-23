//! RD3.17c, RD3.17d: the collinear limit of the spinor functionals (PBE, PBE+rVV10, HSE06 on the
//! one spin axis; r2SCAN on its own frame of `zeta` and `eta`).
//!
//! A converged unrestricted (collinear) state of Au-Be (`pbe-sr`, no spin-orbit term) embedded as
//! `diag(D_up, D_dn)` is a stationary spinor state whose magnetization is `m = (0, 0, n_up - n_dn)`.
//! The spin density changes sign on the grid (the negative lobe is 0.6 percent of the positive one
//! for PBE) and, once the up density is turned by `exp(t A)`, inside the gold sphere (ten sign
//! changes at `t = 0.05`), so the magnetization has nodes: the places where the local frame
//! `n_pm = (n +- |m|) / 2` and one spin axis `n_pm = (n +- u . m) / 2` differ. Both prescriptions
//! must reduce to the unrestricted functional for a collinear state, so the spinor energy and the
//! analytic spinor gradient of the embedded state equal the unrestricted ones to round-off. The
//! gradient of every term is printed next to its unrestricted counterpart, so a miss is attributed
//! to the grid or to the spheres.
//!
//! PBE has no vector term in the spheres (its sphere terms are frozen and linear in the charge), so
//! it tests the grid frame alone; HSE06 adds the spheres' non-collinear polarization of the
//! short-range exchange (`paw::screened_polarization::vector`), which takes the SAME one spin axis
//! as the grid (RD3.17d; RD3.17c's version kept the pointwise `|m(r)|` of the radial magnetization
//! there).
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
        let embedded = spinor_response(&base, &d, functional, None).unwrap();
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
            C64::new(if i < j { value } else if i > j { -value } else { 0. }, 0.)
        });
        let mut off_solution = 0f64;
        for t in [0.05, 0.3] {
            let turn = unitary(&generator, t);
            let up = &turn * &uks.densities[0] * turn.adjoint();
            let down = uks.densities[1].clone();
            let mut moved = DMatrix::<C64>::zeros(2 * m, 2 * m);
            moved.view_mut((0, 0), (m, m)).copy_from(&up);
            moved.view_mut((m, m), (m, m)).copy_from(&down);
            let spinor_energy = spinor_response(&base, &moved, functional, None)
                .unwrap()
                .energy;
            let unrestricted = base.kohn_sham_energy(functional, &[up, down]).unwrap();
            eprintln!(
                "Au-Be pbe-sr {functional}, up density turned by exp(t A), t = {t}: spinor {spinor_energy:.12} \
                 UKS {unrestricted:.12}, difference {:.3e} Ha",
                (spinor_energy - unrestricted).abs()
            );
            off_solution = off_solution.max((spinor_energy - unrestricted).abs());
        }
        let spinor = match base.spinor_gradient_of(&d, functional, embedded.energy) {
            Ok(gradient) => gradient,
            Err(refusal) => panic!("{functional}: the spinor gradient of the embedded state refuses: {refusal}"),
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
        assert!(
            energy_gap < 1e-10,
            "{} vs {}",
            embedded.energy,
            uks.electronic_energy
        );
        assert!(
            largest > 1e-2 && gap < 1e-10,
            "spinor {:?} vs UKS {:?}",
            spinor.total.as_slice(),
            collinear.total.as_slice()
        );
        assert!(
            off_solution < 1e-10,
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
#[ignore = "slow: 191 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_collinear_limit -- --ignored --exact --nocapture an_embedded_collinear_hse06_state_has_the_unrestricted_energy_and_gradient"]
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
