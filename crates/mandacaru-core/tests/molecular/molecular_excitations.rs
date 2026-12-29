//! Linear-response excitations of closed-shell molecules (`molecular::excitations`), checked by
//! identities of the engine's own numbers:
//!
//! - V1/V1b: the kernel of a stable reference is symmetric and positive definite, its
//!   exchange-correlation part attracts, and where the Fock builder is linear (Hartree-Fock, the
//!   exchange of an imaginary change, the +U potential) it is the builder's own change;
//! - V2: the kernel is symmetric;
//! - V3: Davidson roots equal dense eigensolves of the assembled matrices;
//! - V4: with every root, `sum_n omega_n mu_n^2 = 2 d^T (A - B) d` (for a pure functional the
//!   Casida strengths sum to the bare Kohn-Sham ones; TDA does not);
//! - V5: `alpha = 2 sum mu^2 / omega = 4 d^T (A + B)^-1 d`, positive and screened;
//! - V6: the independent and Hartree limits, and a two-level system;
//! - V11: a request that cuts a degenerate multiplet is completed;
//! - V12: results are bit-identical across thread counts;
//! - V16(i): the Hartree kernel of the grid equals the Coulomb pair factors.
use crate::paw_molecular_support;
use crate::point_group_support::aligned_water;

use mandacaru_math::{linalg::real_eigen, Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_models::realtime::Kernel;
use mandacaru_molecular::{
    excitations::excitations, excitations::reference_fock, excitations::Approximation,
    excitations::Blocking, excitations::Excitations, excitations::Request, excitations::Response,
    excitations::Spin, excitations::Unrestricted, excitations::IRREP_PURITY,
    multipoles::position_integrals, MeanField, MolecularIntegrals, ScfOptions,
};
use nalgebra::{DMatrix, DVector};
use paw_molecular_support::{analytic_shells, copper_hydride, dataset, molecule, species, H2};

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    }
}
/// H2 in the minimal numerical all-electron basis (5 Angstrom cell, 0.35 Angstrom grid).
fn hydrogen(ctx: &Context) -> MolecularIntegrals {
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
        [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.35 / 0.529177210903; 3], false, false).unwrap();
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        crate::basis_specs::NAO_SZ,
        "spectral",
        None,
    )
    .unwrap()
}
/// H2 of [`hydrogen`] in the minimal Gaussian basis, whose orbitals are sampled on the uniform
/// grid of the integrals (for the checks that quadrature the orbitals there themselves).
fn gaussian_hydrogen(ctx: &Context) -> MolecularIntegrals {
    let ae = hydrogen(ctx);
    MolecularIntegrals::new(
        ctx,
        ae.geometry.clone(),
        ae.output_grid().clone(),
        crate::basis_specs::GTO_MINIMAL,
        "spectral",
        None,
    )
    .unwrap()
}
/// H2 on the synthetic PAW species with the radial shells `shells` (`[0]` is two-level).
fn paw_hydrogen(ctx: &Context, shells: &[usize]) -> MolecularIntegrals {
    let mut arrays = mandacaru_molecular::paw::Arrays::new();
    let species = species(ctx, &mut arrays);
    molecule(
        ctx,
        &[1, 1],
        &H2,
        paw_molecular_support::CELL,
        0.5,
        (vec![species], vec![0, 0], arrays),
        "raw",
        &analytic_shells(shells),
    )
}
fn reference(integrals: &MolecularIntegrals, method: &str) -> MeanField {
    let state = if method == "rhf" {
        integrals.mean_field("rhf", [1, 1], &options())
    } else {
        integrals.kohn_sham(method, [1, 1], false, &options())
    }
    .unwrap();
    assert!(state.converged);
    state
}
fn request(num_states: usize, approximation: Approximation, spin: Spin) -> Request {
    let mut r = Request::new(num_states);
    r.approximation = approximation;
    r.spin = Some(spin);
    r.tolerance = 1e-9;
    r
}
/// A deterministic trial vector.
fn trial(n: usize, seed: f64) -> DVector<f64> {
    DVector::from_fn(n, |i, _| {
        ((i as f64 + 1.) * seed).sin() / (1. + i as f64).sqrt()
    })
}
fn dense(response: &Response<'_>) -> (DMatrix<f64>, DMatrix<f64>) {
    let n = response.dimension();
    let identity = DMatrix::identity(n, n);
    let sum = response.sum(&identity).unwrap();
    let difference = response.difference(&identity).unwrap();
    (sum, difference)
}
fn symmetric_root(m: &DMatrix<f64>) -> DMatrix<f64> {
    let (values, vectors) = real_eigen(m.clone()).unwrap();
    let d = DMatrix::from_diagonal(&DVector::from_iterator(
        values.len(),
        values.iter().map(|v| v.sqrt()),
    ));
    &vectors * d * vectors.transpose()
}

/// The lowest eigenpair of the symmetric part of `matrix`.
fn lowest(matrix: &DMatrix<f64>) -> (f64, DVector<f64>) {
    let (values, vectors) = real_eigen((matrix + matrix.transpose()) * 0.5).unwrap();
    let k = (0..values.len())
        .min_by(|&a, &b| values[a].total_cmp(&values[b]))
        .unwrap();
    (values[k], vectors.column(k).into_owned())
}

/// The change of the reference's Fock matrices (one density for a restricted singlet change, the
/// two spins' for a triplet one) along the symmetric density change `change`, at unit step: exact
/// where the builder is linear in the change (Hartree-Fock).
fn linear_fock_change(
    integrals: &MolecularIntegrals,
    state: &MeanField,
    spin: Spin,
    change: &DMatrix<C64>,
) -> DMatrix<C64> {
    let d = &state.densities[0];
    let fock = |step: &DMatrix<C64>| match spin {
        Spin::Singlet => reference_fock(integrals, state, &[d + step]).unwrap()[0].clone(),
        _ => reference_fock(integrals, state, &[d + step, d - step]).unwrap()[0].clone(),
    };
    fock(change) - fock(&(change * C64::new(0., 0.)))
}

/// V1: the `A + B` kernel of the reference. It is symmetric, leaves the stable ground state with
/// positive definite `A + B` and `A - B`, and for a Kohn-Sham state its exchange-correlation part
/// attracts: along the lowest mode it lies below the Hartree-only kernel (which is positive
/// semidefinite, and zero for a triplet). The Hartree-Fock builder is linear, so there the kernel
/// is the change of the Fock matrix itself.
fn check_symmetric_channel(
    integrals: &MolecularIntegrals,
    state: &MeanField,
    spin: Spin,
    label: &str,
) {
    let response = Response::new(integrals, state, spin, Kernel::Adiabatic).unwrap();
    let (o, v) = (response.occupied(), response.virtual_orbitals());
    let n = response.dimension();
    let block = DMatrix::from_columns(&[trial(n, 0.731), trial(n, 2.9)]);
    let k = response.symmetric_kernel(&block).unwrap();
    let (ab, ba) = (
        block.column(0).dot(&k.column(1)),
        block.column(1).dot(&k.column(0)),
    );
    assert!(k.amax() > 1e-6, "{label}: the kernel vanishes");
    assert!(
        (ab - ba).abs() < 1e-10 * ab.abs().max(ba.abs()).max(1e-6),
        "{label}: {ab:e} against {ba:e}"
    );
    let (sum, difference) = dense(&response);
    let (softest, mode) = lowest(&sum);
    let (stiffness, _) = lowest(&difference);
    assert!(
        softest > 0. && stiffness > 0.,
        "{label}: unstable, {softest:e} {stiffness:e}"
    );
    if state.functional.is_none() {
        let c = response.orbitals();
        let y = response.matrix(block.column(0).as_slice());
        let change = c.columns(0, o) * &y * c.columns(o, v).transpose();
        let change = (&change + change.transpose()).map(|x| C64::new(x, 0.));
        let exact = linear_fock_change(integrals, state, spin, &change).map(|z| z.re);
        let projected = c.columns(0, o).transpose() * exact * c.columns(o, v);
        let kernel = response.matrix(k.column(0).as_slice());
        let error = (&projected - &kernel).amax();
        assert!(
            error < 1e-9 * kernel.amax(),
            "{label}: kernel misses the Fock change by {error:e}"
        );
    } else {
        let hartree = Response::new(integrals, state, spin, Kernel::Hartree).unwrap();
        let mode = DMatrix::from_column_slice(n, 1, mode.as_slice());
        let along = |r: &Response<'_>| {
            mode.column(0)
                .dot(&r.symmetric_kernel(&mode).unwrap().column(0))
        };
        let (full, coulomb) = (along(&response), along(&hartree));
        eprintln!("{label}: lowest mode kernel {full:.4e}, Hartree {coulomb:.4e}");
        assert!(
            full < coulomb - 1e-6,
            "{label}: {full:e} against {coulomb:e}"
        );
        match spin {
            Spin::Singlet => assert!(coulomb > 0., "{label}: {coulomb:e}"),
            _ => assert!(coulomb.abs() < 1e-12, "{label}: {coulomb:e}"),
        }
    }
}

#[test]
fn the_reference_kernels_are_symmetric_stable_and_attractive() {
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    let integrals = hydrogen(&ctx);
    for method in ["lda", "pbe", "rhf"] {
        let state = reference(&integrals, method);
        for spin in [Spin::Singlet, Spin::Triplet] {
            check_symmetric_channel(
                &integrals,
                &state,
                spin,
                &format!("NAO-AE H2 {method} {spin:?}"),
            );
        }
    }
    let paw = paw_hydrogen(&ctx, &[0, 1]);
    for method in ["lda", "pbe", "rhf"] {
        let state = reference(&paw, method);
        for spin in [Spin::Singlet, Spin::Triplet] {
            check_symmetric_channel(&paw, &state, spin, &format!("PAW H2 {method} {spin:?}"));
        }
    }
}

#[test]
fn the_exchange_kernel_is_the_derivative_in_the_antisymmetric_channel() {
    // V1b: an imaginary antisymmetric change i A of the density moves only the exchange term;
    // the imaginary part of the Fock difference is -K[A], the (A - B) kernel.
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    for (integrals, label) in [
        (hydrogen(&ctx), "NAO-AE"),
        (paw_hydrogen(&ctx, &[0, 1]), "PAW"),
    ] {
        for method in ["rhf", "lda"] {
            let state = reference(&integrals, method);
            let response =
                Response::new(&integrals, &state, Spin::Singlet, Kernel::Adiabatic).unwrap();
            let (o, v) = (response.occupied(), response.virtual_orbitals());
            let c = response.orbitals();
            let y = trial(o * v, 1.37);
            let ym = response.matrix(y.as_slice());
            let a = c.columns(0, o) * &ym * c.columns(o, v).transpose();
            let change = (&a - a.transpose()).map(|x| C64::new(0., x));
            // Exchange is linear in an imaginary change and no density sees it: exact.
            let imaginary =
                linear_fock_change(&integrals, &state, Spin::Singlet, &change).map(|z| z.im);
            let projected = c.columns(0, o).transpose() * imaginary * c.columns(o, v);
            let kernel = response
                .antisymmetric_kernel(&DMatrix::from_column_slice(o * v, 1, y.as_slice()))
                .unwrap();
            let kernel = response.matrix(kernel.column(0).as_slice());
            let error = (&projected - &kernel).amax();
            if method == "rhf" {
                assert!(
                    kernel.amax() > 1e-6,
                    "{label}: the exchange kernel vanishes"
                );
                assert!(error < 1e-7 * kernel.amax(), "{label} rhf: {error:e}");
            } else {
                assert_eq!(
                    kernel.amax(),
                    0.,
                    "{label}: a pure functional has no A - B kernel"
                );
                assert!(
                    projected.amax() < 1e-10,
                    "{label} lda: {}",
                    projected.amax()
                );
            }
        }
    }
}

#[test]
fn the_kernel_is_symmetric() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0, 1]);
    // `pbe+rvv10` carries the nonlocal kernel (`models::nonlocal`) in its singlet: a potential
    // change that is not the derivative of a potential would break the symmetry. (Its effect on
    // H2's bright root, 6e-3 eV, is below what a spectrum resolves; this is its response gate.)
    // `r2scan+rvv10` carries it beside the meta-GGA kernel, through the same grid pipeline.
    for method in ["lda", "pbe", "rhf", "pbe+rvv10", "r2scan+rvv10"] {
        let state = reference(&integrals, method);
        for spin in [Spin::Singlet, Spin::Triplet] {
            let response = Response::new(&integrals, &state, spin, Kernel::Adiabatic).unwrap();
            let n = response.dimension();
            let block = DMatrix::from_columns(&[trial(n, 0.41), trial(n, 2.9)]);
            let k = response.symmetric_kernel(&block).unwrap();
            let (ab, ba) = (
                block.column(0).dot(&k.column(1)),
                block.column(1).dot(&k.column(0)),
            );
            assert!(
                (ab - ba).abs() < 1e-10 * ab.abs().max(ba.abs()).max(1e-12),
                "{method} {spin:?}: {ab} {ba}"
            );
        }
    }
}

#[test]
fn davidson_roots_equal_the_dense_matrices() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0, 1]);
    for method in ["lda", "pbe", "rhf"] {
        let state = reference(&integrals, method);
        for spin in [Spin::Singlet, Spin::Triplet] {
            let response = Response::new(&integrals, &state, spin, Kernel::Adiabatic).unwrap();
            let (sum, difference) = dense(&response);
            let (tda, _) = real_eigen((&sum + &difference) * 0.5).unwrap();
            let root = symmetric_root(&difference);
            let (squares, _) = real_eigen(&root * &sum * &root).unwrap();
            let k = 3.min(response.dimension());
            let found = excitations(
                &integrals,
                &state,
                &request(k, Approximation::TammDancoff, spin),
            )
            .unwrap();
            println!("{method} {spin:?} tda: {}", found.symmetry.summary());
            for (r, e) in found.energies.iter().enumerate() {
                assert!((e - tda[r]).abs() < 1e-10, "{method} {spin:?} TDA root {r}");
            }
            let found =
                excitations(&integrals, &state, &request(k, Approximation::Casida, spin)).unwrap();
            for (r, e) in found.energies.iter().enumerate() {
                assert!(
                    (e - squares[r].sqrt()).abs() < 1e-10,
                    "{method} {spin:?} Casida root {r}"
                );
            }
        }
    }
}

/// The occupied-virtual dipole blocks of the reference's canonical orbitals.
fn dipole_blocks(integrals: &MolecularIntegrals, response: &Response<'_>) -> [DVector<f64>; 3] {
    let (o, v) = (response.occupied(), response.virtual_orbitals());
    let c = response.orbitals();
    position_integrals(integrals, [0.; 3]).unwrap().map(|r| {
        let block = c.columns(0, o).transpose() * r * c.columns(o, v);
        DVector::from_iterator(
            o * v,
            (0..o)
                .flat_map(|i| (0..v).map(move |a| (i, a)))
                .map(|(i, a)| block[(i, a)]),
        )
    })
}

#[test]
fn the_sum_rule_and_the_static_polarizability_hold_in_the_basis() {
    // V4 and the first two equalities of V5, with every root.
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0, 1]);
    for method in ["lda", "pbe", "rhf"] {
        let state = reference(&integrals, method);
        let response = Response::new(&integrals, &state, Spin::Singlet, Kernel::Adiabatic).unwrap();
        let n = response.dimension();
        let (sum, difference) = dense(&response);
        let d = dipole_blocks(&integrals, &response);
        let casida = excitations(
            &integrals,
            &state,
            &request(n, Approximation::Casida, Spin::Singlet),
        )
        .unwrap();
        let tda = excitations(
            &integrals,
            &state,
            &request(n, Approximation::TammDancoff, Spin::Singlet),
        )
        .unwrap();
        let inverse = sum.clone().try_inverse().unwrap();
        for axis in 0..3 {
            let weighted = |e: &mandacaru_molecular::excitations::Excitations| -> f64 {
                e.energies
                    .iter()
                    .zip(&e.transition_dipoles)
                    .map(|(w, mu)| w * mu[axis] * mu[axis])
                    .sum()
            };
            let exact = 2. * d[axis].dot(&(&difference * &d[axis]));
            let scale = exact.abs().max(1e-8);
            assert!(
                (weighted(&casida) - exact).abs() < 1e-9 * scale,
                "{method} axis {axis}: Casida sum rule"
            );
            if method != "rhf" {
                let bare: f64 = 2.
                    * d[axis]
                        .iter()
                        .zip(response.delta())
                        .map(|(x, w)| w * x * x)
                        .sum::<f64>();
                assert!(
                    (exact - bare).abs() < 1e-12 * scale,
                    "{method}: A - B is diagonal"
                );
            }
            if exact.abs() > 1e-6 {
                assert!(
                    (weighted(&tda) - exact).abs() > 1e-8 * scale,
                    "{method}: TDA should miss the sum rule"
                );
            }
            let alpha: f64 = casida
                .energies
                .iter()
                .zip(&casida.transition_dipoles)
                .map(|(w, mu)| 2. * mu[axis] * mu[axis] / w)
                .sum();
            let solved = 4. * d[axis].dot(&(&inverse * &d[axis]));
            assert!(
                (alpha - solved).abs() < 1e-9 * solved.abs().max(1e-8),
                "{method} axis {axis}: polarizability"
            );
        }
    }
}

#[test]
fn the_static_polarizability_is_positive_and_screened_by_the_kernel() {
    // V5 as physics: along the bond the Coulomb field of a Kohn-Sham response opposes the applied
    // one, so its self-consistent polarizability is positive and below the independent-particle
    // one (Hartree-Fock has no such order: its exchange attracts); the two directions across the
    // bond are equivalent.
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0, 1]);
    for method in ["lda", "pbe", "rhf"] {
        let state = reference(&integrals, method);
        let n = Response::new(&integrals, &state, Spin::Singlet, Kernel::Adiabatic)
            .unwrap()
            .dimension();
        let alpha = |coupling: Kernel| -> [f64; 3] {
            let mut wanted = request(n, Approximation::Casida, Spin::Singlet);
            wanted.coupling = coupling;
            let casida = excitations(&integrals, &state, &wanted).unwrap();
            std::array::from_fn(|axis| {
                casida
                    .energies
                    .iter()
                    .zip(&casida.transition_dipoles)
                    .map(|(w, mu)| 2. * mu[axis] * mu[axis] / w)
                    .sum()
            })
        };
        let (screened, bare) = (alpha(Kernel::Adiabatic), alpha(Kernel::Independent));
        eprintln!("{method}: polarizability {screened:?}, independent {bare:?}");
        assert!(screened[2] > 0.1, "{method}: {screened:?}");
        assert!(
            method == "rhf" || screened[2] < bare[2],
            "{method}: {screened:?} against {bare:?}"
        );
        assert!(
            screened.iter().all(|a| *a >= 0.) && (screened[0] - screened[1]).abs() < 1e-8,
            "{method}: {screened:?}"
        );
    }
}

#[test]
fn the_independent_and_hartree_limits() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0, 1]);
    let state = reference(&integrals, "lda");
    // No kernel: the bare orbital-energy differences, A = A + B = A - B = diag.
    let independent =
        Response::new(&integrals, &state, Spin::Singlet, Kernel::Independent).unwrap();
    let mut gaps = independent.delta().to_vec();
    gaps.sort_by(f64::total_cmp);
    let mut r = request(3, Approximation::Casida, Spin::Singlet);
    r.coupling = Kernel::Independent;
    let found = excitations(&integrals, &state, &r).unwrap();
    for (k, e) in found.energies.iter().enumerate() {
        assert!((e - gaps[k]).abs() < 1e-12);
    }
    // The Hartree kernel: no triplet coupling at all, and the singlet's equals four times the
    // Coulomb pair factors of the same grid (V16(i)).
    let hartree = Response::new(&integrals, &state, Spin::Triplet, Kernel::Hartree).unwrap();
    let n = hartree.dimension();
    let block = DMatrix::from_columns(&[trial(n, 0.9)]);
    assert_eq!(hartree.symmetric_kernel(&block).unwrap().amax(), 0.);
    // On the all-electron basis the Cholesky factors are the grid Poisson of the same pair
    // densities, so the two Coulomb routes agree to the factorization's tolerance.
    let ae = hydrogen(&ctx);
    let state = reference(&ae, "lda");
    let singlet = Response::new(&ae, &state, Spin::Singlet, Kernel::Hartree).unwrap();
    let n = singlet.dimension();
    let block = DMatrix::from_columns(&[trial(n, 0.9)]);
    let grid = singlet.matrix(
        singlet
            .symmetric_kernel(&block)
            .unwrap()
            .column(0)
            .as_slice(),
    );
    let eri = ae.eri().unwrap();
    let (o, v) = (singlet.occupied(), singlet.virtual_orbitals());
    let c = singlet.orbitals();
    let y = singlet.matrix(block.column(0).as_slice());
    let m = c.nrows();
    let mut exact = DMatrix::<f64>::zeros(o, v);
    for i in 0..o {
        for a in 0..v {
            let mut value = 0.;
            for j in 0..o {
                for b in 0..v {
                    let mut ij = 0.;
                    for p in 0..m {
                        for q in 0..m {
                            for rr in 0..m {
                                for s in 0..m {
                                    ij += c[(p, i)]
                                        * c[(q, o + a)]
                                        * c[(rr, j)]
                                        * c[(s, o + b)]
                                        * eri.value(p, rr, q, s);
                                }
                            }
                        }
                    }
                    value += ij * y[(j, b)];
                }
            }
            exact[(i, a)] = 4. * value;
        }
    }
    let error = (&grid - &exact).amax();
    assert!(
        error < 1e-6 * exact.amax(),
        "grid Hartree kernel against the Cholesky factors: {error:e}"
    );
}

#[test]
fn a_two_level_system_has_the_closed_form_roots() {
    // V6: one s function per atom, so one occupied and one empty orbital.
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0]);
    for method in ["lda", "pbe", "rhf"] {
        let state = reference(&integrals, method);
        for spin in [Spin::Singlet, Spin::Triplet] {
            let response = Response::new(&integrals, &state, spin, Kernel::Adiabatic).unwrap();
            assert_eq!(response.dimension(), 1);
            let delta = response.delta()[0];
            let unit = DMatrix::from_element(1, 1, 1.);
            let s = response.sum(&unit).unwrap()[(0, 0)];
            let d = response.difference(&unit).unwrap()[(0, 0)];
            let tda = excitations(
                &integrals,
                &state,
                &request(1, Approximation::TammDancoff, spin),
            )
            .unwrap();
            let casida =
                excitations(&integrals, &state, &request(1, Approximation::Casida, spin)).unwrap();
            assert!((tda.energies[0] - 0.5 * (s + d)).abs() < 1e-13);
            assert!((casida.energies[0] - (s * d).sqrt()).abs() < 1e-13);
            if method != "rhf" {
                assert!((d - delta).abs() < 1e-15, "{method}: A - B is the gap");
            }
            let plus = casida.plus[0][0][(0, 0)];
            let minus = casida.minus[0][0][(0, 0)];
            assert!((plus * minus - 1.).abs() < 1e-13, "(X + Y)(X - Y) = 1");
            assert!(
                (plus * plus - d / casida.energies[0]).abs() < 1e-12,
                "(X + Y)^2 = (A - B) / omega"
            );
        }
    }
}

#[test]
fn a_request_that_cuts_a_multiplet_is_completed() {
    // V11: H2 with p functions has degenerate pi transitions.
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0, 1]);
    let state = reference(&integrals, "lda");
    let all = excitations(
        &integrals,
        &state,
        &request(6, Approximation::TammDancoff, Spin::Singlet),
    )
    .unwrap();
    let cut = (0..all.energies.len() - 1)
        .find(|&k| all.energies[k + 1] - all.energies[k] < 1e-6)
        .expect("H2 with p functions has a degenerate pair");
    let found = excitations(
        &integrals,
        &state,
        &request(cut + 1, Approximation::TammDancoff, Spin::Singlet),
    )
    .unwrap();
    println!("multiplet: {}", found.symmetry.summary());
    assert!(found.added >= 1, "the multiplet is completed");
    assert_eq!(found.energies.len(), found.requested + found.added);
    let pair: f64 = found.oscillator_strengths[cut..cut + 2].iter().sum();
    let reference_pair: f64 = all.oscillator_strengths[cut..cut + 2].iter().sum();
    assert!(
        (pair - reference_pair).abs() < 1e-9 * reference_pair.max(1e-9),
        "summed strengths are frame-invariant"
    );
}

#[test]
fn thread_counts_give_identical_excitations() {
    // V12: the same reference, the response run on one and on four threads.
    let one = Context::new(Some(1), 256 << 20).unwrap();
    let four = Context::new(Some(4), 256 << 20).unwrap();
    let mut integrals = paw_hydrogen(&one, &[0, 1]);
    for method in ["lda", "pbe"] {
        let state = reference(&integrals, method);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            integrals.context = one.clone();
            let a = excitations(
                &integrals,
                &state,
                &request(4, approximation, Spin::Singlet),
            )
            .unwrap();
            integrals.context = four.clone();
            let b = excitations(
                &integrals,
                &state,
                &request(4, approximation, Spin::Singlet),
            )
            .unwrap();
            assert_eq!(a.energies, b.energies, "{method} {approximation:?}");
            assert_eq!(a.oscillator_strengths, b.oscillator_strengths);
        }
        integrals.context = one.clone();
    }
}

#[test]
fn the_one_center_diagnostic_is_reported_for_paw_kohn_sham_only() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let paw = paw_hydrogen(&ctx, &[0, 1]);
    let state = reference(&paw, "lda");
    let singlet = excitations(
        &paw,
        &state,
        &request(3, Approximation::TammDancoff, Spin::Singlet),
    )
    .unwrap();
    let shifts = singlet
        .one_center_hartree
        .as_ref()
        .expect("PAW Kohn-Sham reports it");
    assert!(shifts.iter().all(|s| s.is_finite()) && shifts.iter().any(|s| *s != 0.));
    let triplet = excitations(
        &paw,
        &state,
        &request(3, Approximation::TammDancoff, Spin::Triplet),
    )
    .unwrap();
    assert!(triplet.one_center_hartree.unwrap().iter().all(|s| *s == 0.));
    let hf = reference(&paw, "rhf");
    assert!(excitations(
        &paw,
        &hf,
        &request(2, Approximation::TammDancoff, Spin::Singlet)
    )
    .unwrap()
    .one_center_hartree
    .is_none());
    // H2 in the minimal basis has one occupied and one empty orbital: one transition.
    let ae = hydrogen(&ctx);
    let state = reference(&ae, "lda");
    assert!(excitations(
        &ae,
        &state,
        &request(1, Approximation::TammDancoff, Spin::Singlet)
    )
    .unwrap()
    .one_center_hartree
    .is_none());
}

#[test]
fn triplets_have_no_dipole_and_singlet_strengths_follow_the_dipoles() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0, 1]);
    let state = reference(&integrals, "pbe");
    let triplet = excitations(
        &integrals,
        &state,
        &request(3, Approximation::Casida, Spin::Triplet),
    )
    .unwrap();
    assert!(triplet.oscillator_strengths.iter().all(|f| *f == 0.));
    let singlet = excitations(
        &integrals,
        &state,
        &request(3, Approximation::Casida, Spin::Singlet),
    )
    .unwrap();
    for (k, (f, mu)) in singlet
        .oscillator_strengths
        .iter()
        .zip(&singlet.transition_dipoles)
        .enumerate()
    {
        let expected = 2. / 3. * singlet.energies[k] * mu.iter().map(|x| x * x).sum::<f64>();
        assert!((f - expected).abs() <= 1e-15 * expected.max(1.));
        let weights: f64 = singlet.nto_weights[k].iter().sum();
        assert!((weights - 1.).abs() < 1e-12);
    }
    // The lowest singlet of H2 is the bright sigma_g -> sigma_u transition along the bond.
    assert!(singlet.transition_dipoles[0][2].abs() > 0.1);
}

#[test]
fn unsupported_references_raise_by_name() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let integrals = hydrogen(&ctx);
    let open = integrals
        .kohn_sham("lda", [1, 1], true, &options())
        .unwrap();
    // An unrestricted reference takes no spin symmetry.
    let mut singlet = Request::new(1);
    singlet.spin = Some(Spin::Singlet);
    let error = excitations(&integrals, &open, &singlet).err().unwrap();
    assert!(error.to_string().contains("spin-conserving"), "{error}");
    let state = reference(&integrals, "lda");
    let error = excitations(&integrals, &state, &Request::new(10_000))
        .err()
        .unwrap();
    assert!(error.to_string().contains("exceeds"), "{error}");
}

/// Water on the shipped library (`$MANDACARU_PAW_PATH`; a missing library FAILS): LDA on
/// `lda-sr` and PBE on `pbe-sr`, singlets and triplets, TDA and Casida, against dense solves,
/// with the energies and strengths printed (5 s in release-test, measured 2026-11-12).
#[test]
fn water_roots_on_the_library_datasets_match_dense_solves() {
    use paw_molecular_support::dataset;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let water = [
        [0.11, 0.07, 0.12],
        [1.55, 0.04, -0.93],
        [-1.43, -0.05, -0.97],
    ];
    for (set, name) in [("lda-sr", "lda"), ("pbe-sr", "pbe")] {
        let mut arrays = mandacaru_molecular::paw::Arrays::new();
        let oxygen = dataset::species(&ctx, &mut arrays, &dataset::read(&ctx, set, "O"));
        let hydrogen = dataset::species(&ctx, &mut arrays, &dataset::read(&ctx, set, "H"));
        let integrals = molecule(
            &ctx,
            &[8, 1, 1],
            &water,
            12.,
            0.5,
            (vec![oxygen, hydrogen], vec![0, 1, 1], arrays),
            "raw",
            &analytic_shells(&[0, 1, 2]),
        );
        let state = integrals
            .kohn_sham(name, [4, 4], false, &options())
            .unwrap();
        assert!(state.converged);
        for spin in [Spin::Singlet, Spin::Triplet] {
            let response = Response::new(&integrals, &state, spin, Kernel::Adiabatic).unwrap();
            let (sum, difference) = dense(&response);
            let (tda, _) = real_eigen((&sum + &difference) * 0.5).unwrap();
            let root = symmetric_root(&difference);
            let (squares, _) = real_eigen(&root * &sum * &root).unwrap();
            for approximation in [Approximation::TammDancoff, Approximation::Casida] {
                let found =
                    excitations(&integrals, &state, &request(5, approximation, spin)).unwrap();
                for (k, e) in found.energies.iter().enumerate() {
                    let exact = match approximation {
                        Approximation::TammDancoff => tda[k],
                        Approximation::Casida => squares[k].sqrt(),
                    };
                    assert!(
                        (e - exact).abs() < 1e-9,
                        "{set} {spin:?} {approximation:?} root {k}"
                    );
                }
                println!(
                    "{set} {spin:?} {approximation:?}: energies {:?} strengths {:?} one-center {:?}",
                    found.energies, found.oscillator_strengths, found.one_center_hartree
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Water centered in a 12 Bohr cell on the shipped library set `set` (oxygen has a partial core
/// and, like hydrogen, the relativistic exchange factor), with analytic s, p and d shells.
fn library_water(ctx: &Context, set: &str) -> MolecularIntegrals {
    let mut arrays = mandacaru_molecular::paw::Arrays::new();
    let (o, h) = (dataset::read(ctx, set, "O"), dataset::read(ctx, set, "H"));
    assert!(
        o.relativistic_exchange && h.relativistic_exchange,
        "{set}: the case needs the relativistic factor"
    );
    let oxygen = dataset::species(ctx, &mut arrays, &o);
    let hydrogen = dataset::species(ctx, &mut arrays, &h);
    molecule(
        ctx,
        &[8, 1, 1],
        &[[6.11, 6.07, 6.12], [7.55, 6.04, 5.07], [4.57, 5.95, 5.03]],
        12.,
        0.5,
        (vec![oxygen, hydrogen], vec![0, 1, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1, 2]),
    )
}

#[test]
fn the_kernel_of_library_water_is_symmetric_stable_and_attractive() {
    // V1 with a partial core in the XC density and the relativistic exchange factor.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    for (set, name) in [("lda-sr", "lda"), ("pbe-sr", "pbe")] {
        let integrals = library_water(&ctx, set);
        let state = integrals
            .kohn_sham(name, [4, 4], false, &options())
            .unwrap();
        assert!(state.converged);
        for spin in [Spin::Singlet, Spin::Triplet] {
            check_symmetric_channel(&integrals, &state, spin, &format!("{set} water {spin:?}"));
        }
    }
}

#[test]
fn an_unstable_restricted_reference_raises_in_both_approximations() {
    // H2 stretched to 5 Bohr: the restricted LDA state lies above a triplet of its own response
    // (the symmetry-broken unrestricted state), so the triplet roots are not excitations.
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let stretched = |d: f64| {
        let mut arrays = mandacaru_molecular::paw::Arrays::new();
        let h = dataset::species(&ctx, &mut arrays, &dataset::read(&ctx, "lda-sr", "H"));
        molecule(
            &ctx,
            &[1, 1],
            &[[6., 6., 6. - d / 2.], [6., 6., 6. + d / 2.]],
            14.,
            0.5,
            (vec![h], vec![0, 0], arrays),
            "raw",
            &analytic_shells(&[0, 1]),
        )
    };
    let bound = stretched(1.4);
    let state = reference(&bound, "lda");
    for approximation in [Approximation::TammDancoff, Approximation::Casida] {
        let found = excitations(&bound, &state, &request(1, approximation, Spin::Triplet)).unwrap();
        assert!(found.energies[0] > 0.);
        println!("bound H2 {approximation:?}: {}", found.symmetry.summary());
    }
    let apart = stretched(5.0);
    let state = reference(&apart, "lda");
    let error = excitations(
        &apart,
        &state,
        &request(1, Approximation::TammDancoff, Spin::Triplet),
    )
    .err()
    .expect("a negative TDA triplet is refused");
    println!("unstable tda: {error}");
    assert!(
        error.to_string().contains("non-positive root")
            && error.to_string().contains("unrestricted"),
        "{error}"
    );
    let error = excitations(
        &apart,
        &state,
        &request(1, Approximation::Casida, Spin::Triplet),
    )
    .err()
    .expect("an imaginary Casida triplet is refused");
    println!("unstable casida: {error}");
    assert!(
        error.to_string().contains("no real root") && !error.to_string().contains("tda"),
        "{error}"
    );
}

#[test]
fn the_one_center_dipole_has_the_far_field_coulomb_scale_and_sign() {
    // O and H 15 Bohr apart along x (the analytic functions end at 7 Bohr, so the supports are
    // disjoint). The pair density of the orthonormal s and p_x functions of
    // oxygen has no charge and is a pure dipole, so its Coulomb integral with the unit charge of
    // the hydrogen s function is <s|x|p_x> / R^2. The one-center L = 1 block carries a few
    // percent of the moment, so a wrong scale or sign of it would show here.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut arrays = mandacaru_molecular::paw::Arrays::new();
    let oxygen = dataset::species(&ctx, &mut arrays, &dataset::read(&ctx, "lda-sr", "O"));
    let hydrogen = dataset::species(&ctx, &mut arrays, &dataset::read(&ctx, "lda-sr", "H"));
    let r = 15.;
    let integrals = molecule(
        &ctx,
        &[8, 1],
        &[[7.5, 15., 15.], [7.5 + r, 15., 15.]],
        30.,
        0.5,
        (vec![oxygen, hydrogen], vec![0, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1, 2]),
    );
    // Functions in order: oxygen s (0), p with m = -1, 0, 1 (y, z, x: 1, 2, 3), d (4-8); hydrogen s (9).
    let (s, px, w) = (0, 3, 9);
    let moment = position_integrals(&integrals, [0.; 3]).unwrap()[0][(s, px)];
    let coulomb = integrals.eri().unwrap().value(s, w, px, w);
    let ratio = coulomb / (moment / (r * r));
    println!("far-field ratio {ratio:.7} (moment {moment:.6})");
    assert!(moment.abs() > 0.1, "the s-p_x moment is large: {moment}");
    assert!(
        (ratio - 1.).abs() < 1e-4,
        "far-field ratio {ratio} (moment {moment}, Coulomb {coulomb:e})"
    );
}

#[test]
fn the_two_level_roots_follow_independently_computed_integrals() {
    // V6 with integrals built outside the response code: (ia|ia) from the Cholesky factors and the
    // XC kernel integrals from the point function's second partials.
    use mandacaru_math::storage::SampleBlocks;
    use mandacaru_models::xc;
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let integrals = gaussian_hydrogen(&ctx);
    let state = reference(&integrals, "lda");
    let (m, n, dv) = (
        integrals.m(),
        integrals.grid.index.points(),
        integrals.grid.index.dv(),
    );
    let response = Response::new(&integrals, &state, Spin::Singlet, Kernel::Adiabatic).unwrap();
    assert_eq!(
        (response.occupied(), response.virtual_orbitals(), m),
        (1, 1, 2)
    );
    let c = response.orbitals().clone();
    let mut phi = [vec![0.; n], vec![0.; n]];
    let mut blocks = SampleBlocks::new(&ctx, &integrals.orthonormal_samples, m, n).unwrap();
    let stride = blocks.stride();
    for start in (0..n).step_by(stride) {
        let count = blocks.load(start).unwrap();
        let samples = nalgebra::DMatrixView::from_slice_with_strides_generic(
            blocks.values(),
            nalgebra::Dyn(count),
            nalgebra::Dyn(m),
            nalgebra::Const::<1>,
            nalgebra::Dyn(stride),
        );
        let mo = samples * &c;
        for i in 0..count {
            phi[0][start + i] = mo[(i, 0)];
            phi[1][start + i] = mo[(i, 1)];
        }
    }
    let (mut singlet_xc, mut triplet_xc) = (0., 0.);
    for k in 0..n {
        let rho = phi[0][k] * phi[0][k];
        if rho < 1e-9 {
            continue;
        }
        let pair = (phi[0][k] * phi[1][k]).powi(2);
        let (_, _, hessian) = xc::point_hessian(
            mandacaru_models::Semilocal::parse("lda").unwrap(),
            [rho, rho, 0., 0., 0.],
            false,
        )
        .unwrap();
        let (same, other) = (hessian[0][0], hessian[0][1]);
        singlet_xc += pair * (same + other) * dv;
        triplet_xc += pair * (same - other) * dv;
    }
    let eri = integrals.eri().unwrap();
    let mut coulomb = 0.;
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    coulomb +=
                        c[(p, 0)] * c[(q, 1)] * c[(r, 0)] * c[(s, 1)] * eri.value(p, r, q, s);
                }
            }
        }
    }
    let delta = response.delta()[0];
    for spin in [Spin::Singlet, Spin::Triplet] {
        // A + B and A of the closed-shell two-level system; A - B is the gap.
        let (sum, resonant) = match spin {
            Spin::Singlet => (
                delta + 4. * coulomb + 2. * singlet_xc,
                delta + 2. * coulomb + singlet_xc,
            ),
            _ => (delta + 2. * triplet_xc, delta + triplet_xc),
        };
        let tda = excitations(
            &integrals,
            &state,
            &request(1, Approximation::TammDancoff, spin),
        )
        .unwrap();
        let casida =
            excitations(&integrals, &state, &request(1, Approximation::Casida, spin)).unwrap();
        assert!(
            (tda.energies[0] - resonant).abs() < 1e-8,
            "{spin:?} TDA {} vs {resonant}",
            tda.energies[0]
        );
        let exact = (delta * sum).sqrt();
        assert!(
            (casida.energies[0] - exact).abs() < 1e-8,
            "{spin:?} Casida {} vs {exact}",
            casida.energies[0]
        );
    }
}

#[test]
fn the_all_electron_screened_hybrid_kernel_is_stable_and_its_exchange_exact() {
    // The fast HSE06 gate (no PAW spheres): V1 for singlets and triplets, V1b for the exchange.
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let integrals = hydrogen(&ctx);
    let state = reference(&integrals, "hse06");
    for spin in [Spin::Singlet, Spin::Triplet] {
        check_symmetric_channel(
            &integrals,
            &state,
            spin,
            &format!("NAO-AE H2 hse06 {spin:?}"),
        );
    }
    let response = Response::new(&integrals, &state, Spin::Singlet, Kernel::Adiabatic).unwrap();
    let unit = DMatrix::from_element(1, 1, 1.);
    let k = response.antisymmetric_kernel(&unit).unwrap()[(0, 0)];
    let c = response.orbitals();
    let a = c.column(0) * c.column(1).transpose();
    let change = (&a - a.transpose()).map(|x| C64::new(0., x));
    let imaginary = linear_fock_change(&integrals, &state, Spin::Singlet, &change).map(|z| z.im);
    let projected = (c.column(0).transpose() * imaginary * c.column(1))[(0, 0)];
    assert!(
        k.abs() > 1e-6 && (projected - k).abs() < 1e-7 * k.abs(),
        "{projected} against {k}"
    );
}

#[test]
fn the_velocity_form_follows_the_length_form_on_a_resolved_basis() {
    // A diagnostic of the basis, not an identity: for exact states of a local Hamiltonian
    // <0|grad|n> = omega <0|r|n>. Triplets have neither moment.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    for (integrals, label, particles) in [
        (hydrogen(&ctx), "NAO-AE H2", [1, 1]),
        (paw_hydrogen(&ctx, &[0, 1]), "PAW H2", [1, 1]),
        (library_water(&ctx, "lda-sr"), "lda-sr water", [4, 4]),
    ] {
        let state = integrals
            .kohn_sham("lda", particles, false, &options())
            .unwrap();
        let n = Response::new(&integrals, &state, Spin::Singlet, Kernel::Adiabatic)
            .unwrap()
            .dimension();
        let casida = excitations(
            &integrals,
            &state,
            &request(n.min(6), Approximation::Casida, Spin::Singlet),
        )
        .unwrap();
        for k in 0..casida.energies.len() {
            println!(
                "{label} root {k}: omega {:.6} Ha f_length {:.6} f_velocity {:.6} mu {:?} p/omega {:?}",
                casida.energies[k],
                casida.oscillator_strengths[k],
                casida.velocity_oscillator_strengths[k],
                casida.transition_dipoles[k],
                casida.transition_velocities[k].map(|p| p / casida.energies[k])
            );
        }
        let triplet = excitations(
            &integrals,
            &state,
            &request(n.min(2), Approximation::Casida, Spin::Triplet),
        )
        .unwrap();
        assert!(triplet
            .velocity_oscillator_strengths
            .iter()
            .all(|f| *f == 0.));
    }
}

/// NH2 (a doublet with a nondegenerate singly occupied orbital) on the shipped library set `set`,
/// with analytic s, p and d shells: 4 alpha and 3 beta valence electrons.
fn library_amidogen(ctx: &Context, set: &str) -> MolecularIntegrals {
    let mut arrays = mandacaru_molecular::paw::Arrays::new();
    let nitrogen = dataset::species(ctx, &mut arrays, &dataset::read(ctx, set, "N"));
    let hydrogen = dataset::species(ctx, &mut arrays, &dataset::read(ctx, set, "H"));
    molecule(
        ctx,
        &[7, 1, 1],
        // The geometry of the 12 Bohr box moved by 1.5 Bohr into a 9 Bohr box (18 nodes of 0.5
        // Bohr): every check here compares routes of one discretized model (test budget,
        // 2026-12-09).
        &[[4.53, 4.55, 4.81], [6.03, 4.52, 3.58], [2.99, 4.47, 3.62]],
        9.,
        0.5,
        (vec![nitrogen, hydrogen], vec![0, 1, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1, 2]),
    )
}
fn unrestricted_reference(
    integrals: &MolecularIntegrals,
    method: &str,
    particles: [usize; 2],
) -> MeanField {
    let state = if method == "uhf" {
        integrals.mean_field("uhf", particles, &options())
    } else {
        integrals.kohn_sham(method, particles, true, &options())
    }
    .unwrap();
    assert!(state.converged && state.method == mandacaru_models::spin::SpinRep::Unrestricted);
    state
}
fn unrestricted_request(num_states: usize, approximation: Approximation) -> Request {
    let mut r = Request::new(num_states);
    r.approximation = approximation;
    r.tolerance = 1e-9;
    r
}

/// The change of the two spins' Fock matrices along the two spins' density changes `changes`, at
/// unit step: exact where the builder is linear in them (Hartree-Fock).
fn linear_spin_fock_change(
    integrals: &MolecularIntegrals,
    state: &MeanField,
    changes: &[DMatrix<C64>],
) -> Vec<DMatrix<C64>> {
    let at = |h: f64| {
        let densities: Vec<DMatrix<C64>> = (0..2)
            .map(|s| &state.densities[s] + &changes[s] * C64::new(h, 0.))
            .collect();
        reference_fock(integrals, state, &densities).unwrap()
    };
    let (moved, here) = (at(1.), at(0.));
    (0..2).map(|s| &moved[s] - &here[s]).collect()
}

/// [`check_symmetric_channel`] on an unrestricted reference, both spin blocks together.
fn check_unrestricted_channel(integrals: &MolecularIntegrals, state: &MeanField, label: &str) {
    let response = Unrestricted::new(integrals, state, Kernel::Adiabatic).unwrap();
    let n = response.dimension();
    let block = DMatrix::from_columns(&[trial(n, 0.731), trial(n, 2.9)]);
    let k = response.symmetric_kernel(&block).unwrap();
    let (ab, ba) = (
        block.column(0).dot(&k.column(1)),
        block.column(1).dot(&k.column(0)),
    );
    assert!(k.amax() > 1e-6, "{label}: the kernel vanishes");
    assert!(
        (ab - ba).abs() < 1e-10 * ab.abs().max(ba.abs()).max(1e-6),
        "{label}: {ab:e} against {ba:e}"
    );
    let identity = DMatrix::identity(n, n);
    let (softest, mode) = lowest(&response.sum(&identity).unwrap());
    let (stiffness, _) = lowest(&response.difference(&identity).unwrap());
    assert!(
        softest > 0. && stiffness > 0.,
        "{label}: unstable, {softest:e} {stiffness:e}"
    );
    if state.functional.is_none() {
        let blocks = response.matrices(block.column(0).as_slice());
        let changes: Vec<DMatrix<C64>> = (0..2)
            .map(|s| {
                let (o, v) = response.channel(s);
                let c = response.orbitals(s);
                let d = c.columns(0, o) * &blocks[s] * c.columns(o, v).transpose();
                (&d + d.transpose()).map(|x| C64::new(x, 0.))
            })
            .collect();
        let exact = linear_spin_fock_change(integrals, state, &changes);
        let kernel = response.matrices(k.column(0).as_slice());
        for s in 0..2 {
            let (o, v) = response.channel(s);
            let c = response.orbitals(s);
            let projected = c.columns(0, o).transpose() * exact[s].map(|z| z.re) * c.columns(o, v);
            let error = (&projected - &kernel[s]).amax();
            assert!(
                error < 1e-9 * kernel[s].amax(),
                "{label} spin {s}: kernel misses the Fock change by {error:e}"
            );
        }
    } else {
        let hartree = Unrestricted::new(integrals, state, Kernel::Hartree).unwrap();
        let mode = DMatrix::from_column_slice(n, 1, mode.as_slice());
        let along = |r: &Unrestricted<'_>| {
            mode.column(0)
                .dot(&r.symmetric_kernel(&mode).unwrap().column(0))
        };
        let (full, coulomb) = (along(&response), along(&hartree));
        eprintln!("{label}: lowest mode kernel {full:.4e}, Hartree {coulomb:.4e}");
        assert!(
            coulomb > -1e-12 && full < coulomb - 1e-6,
            "{label}: {full:e} against {coulomb:e}"
        );
    }
}

#[test]
fn the_unrestricted_kernel_of_an_open_shell_is_stable_and_attractive() {
    // V1 and V1b on NH2: UKS LDA and PBE (partial core, relativistic exchange factor) and UHF.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // Each functional on its own library set (PBE on `pbe-sr`, as a calculation selects it).
    let pbe = library_amidogen(&ctx, "pbe-sr");
    let state = unrestricted_reference(&pbe, "pbe", [4, 3]);
    check_unrestricted_channel(&pbe, &state, "NH2 pbe on pbe-sr");
    let integrals = library_amidogen(&ctx, "lda-sr");
    let lda = unrestricted_reference(&integrals, "lda", [4, 3]);
    check_unrestricted_channel(&integrals, &lda, "NH2 lda");
    let state = unrestricted_reference(&integrals, "uhf", [4, 3]);
    check_unrestricted_channel(&integrals, &state, "NH2 uhf");
    let response = Unrestricted::new(&integrals, &state, Kernel::Adiabatic).unwrap();
    let n = response.dimension();
    let y = trial(n, 1.37);
    let blocks = response.matrices(y.as_slice());
    let changes: Vec<DMatrix<C64>> = (0..2)
        .map(|s| {
            let (o, v) = response.channel(s);
            let c = response.orbitals(s);
            let a = c.columns(0, o) * &blocks[s] * c.columns(o, v).transpose();
            (&a - a.transpose()).map(|x| C64::new(0., x))
        })
        .collect();
    let change = linear_spin_fock_change(&integrals, &state, &changes);
    let kernel = response
        .antisymmetric_kernel(&DMatrix::from_column_slice(n, 1, y.as_slice()))
        .unwrap();
    let kernel = response.matrices(kernel.column(0).as_slice());
    for s in 0..2 {
        let (o, v) = response.channel(s);
        let c = response.orbitals(s);
        let imaginary = change[s].map(|z| z.im);
        let projected = c.columns(0, o).transpose() * imaginary * c.columns(o, v);
        let error = (&projected - &kernel[s]).amax();
        assert!(
            kernel[s].amax() > 1e-6 && error < 1e-7 * kernel[s].amax(),
            "UHF spin {s}: {error:e}"
        );
    }
}

#[test]
fn the_sphere_polarization_of_a_polarized_reference_agrees_with_the_spinor_route() {
    // HSE06 on the synthetic PAW H2+ (one alpha electron): the spheres' spin polarization at a
    // polarized reference. The spin-conserving roots of the unrestricted response are roots of the
    // spinor one, whose noncollinear kernel and spheres are assembled on their own.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0, 1]);
    let state = unrestricted_reference(&integrals, "hse06", [1, 0]);
    let spinor = integrals.spinor_kohn_sham("hse06", 1, &options()).unwrap();
    assert!(spinor.converged);
    let collinear = excitations(
        &integrals,
        &state,
        &unrestricted_request(2, Approximation::TammDancoff),
    )
    .unwrap();
    let mut wanted = Request::new(6);
    wanted.approximation = Approximation::TammDancoff;
    wanted.tolerance = 1e-9;
    let spinors = excitations(&integrals, &spinor, &wanted).unwrap();
    for root in &collinear.energies {
        let miss = spinors
            .energies
            .iter()
            .map(|w| (w - root).abs())
            .fold(f64::MAX, f64::min);
        assert!(miss < 1e-7, "{root} against {:?}", spinors.energies);
    }
    check_unrestricted_channel(&integrals, &state, "PAW H2+ hse06");
}

#[test]
fn an_all_electron_closed_shell_through_the_unrestricted_path_is_a_singlet_and_a_triplet() {
    // The fast V8 gate: H2 in the minimal basis has one transition per spin, so the unrestricted path gives
    // exactly the singlet and the triplet, with <S^2> 0 and 2. `pbe+rvv10` carries the nonlocal
    // kernel on the total-density change: `dn_up + dn_dn` here, `2 dn` and zero restricted.
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let integrals = hydrogen(&ctx);
    // `r2scan+rvv10` the same beside the meta-GGA kernel.
    for (method, restricted) in [
        ("lda", "lda"),
        ("uhf", "rhf"),
        ("pbe+rvv10", "pbe+rvv10"),
        ("r2scan+rvv10", "r2scan+rvv10"),
    ] {
        let open = unrestricted_reference(&integrals, method, [1, 1]);
        let closed = reference(&integrals, restricted);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let singlet = excitations(
                &integrals,
                &closed,
                &request(1, approximation, Spin::Singlet),
            )
            .unwrap();
            let triplet = excitations(
                &integrals,
                &closed,
                &request(1, approximation, Spin::Triplet),
            )
            .unwrap();
            let found =
                excitations(&integrals, &open, &unrestricted_request(2, approximation)).unwrap();
            let squared = found.spin_squared.unwrap();
            assert!(
                (found.energies[0] - triplet.energies[0]).abs() < 1e-8,
                "{method} {approximation:?}"
            );
            assert!(
                (found.energies[1] - singlet.energies[0]).abs() < 1e-8,
                "{method} {approximation:?}"
            );
            assert!(
                (squared[0] - 2.).abs() < 1e-8 && squared[1].abs() < 1e-8,
                "{method}: {squared:?}"
            );
            assert!((found.oscillator_strengths[1] - singlet.oscillator_strengths[0]).abs() < 1e-8);
            assert!(found.oscillator_strengths[0].abs() < 1e-12);
        }
    }
}

#[test]
fn the_meta_gga_kernel_is_symmetric_stable_and_attractive() {
    // V1 for r2SCAN: the kinetic-density and product-rule gradient responses, restricted singlet
    // and triplet on H2 (NAO-AE and synthetic PAW). The open shell is the next test.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    for (integrals, label) in [
        (hydrogen(&ctx), "NAO-AE H2"),
        (paw_hydrogen(&ctx, &[0, 1]), "PAW H2"),
    ] {
        let state = reference(&integrals, "r2scan");
        for spin in [Spin::Singlet, Spin::Triplet] {
            check_symmetric_channel(
                &integrals,
                &state,
                spin,
                &format!("{label} r2scan {spin:?}"),
            );
        }
    }
}

#[test]
fn a_rounding_sized_negative_total_gradient_contraction_is_zero_and_a_real_one_raises() {
    // `suu + 2 sud + sdd` cancels to rounding where the spin gradients are opposite. The point is
    // the H2 midpoint of the triplet trial density that raised "must be nonnegative"
    // (sigma = -1.65e-24 against suu + sdd = 2.6e-8, half an ulp of the sum).
    use mandacaru_models::xc;
    let (suu, sud, sdd) = (
        1.3044386476184982e-8,
        -1.3044386475288054e-8,
        1.3044386474391124e-8,
    );
    assert!(suu + 2. * sud + sdd < 0.);
    let point = |sud: f64| {
        [
            0.11695117185962953,
            0.11696117484947544,
            suu,
            sud,
            sdd,
            0.05,
            0.05,
        ]
    };
    let (energy, partials) = xc::point_partials(
        mandacaru_models::Semilocal::parse("r2scan").unwrap(),
        point(sud),
        false,
    )
    .unwrap();
    let (zero, _) = xc::point_partials(
        mandacaru_models::Semilocal::parse("r2scan").unwrap(),
        point(-0.5 * (suu + sdd)),
        false,
    )
    .unwrap();
    assert!(energy.is_finite() && partials.iter().all(|v| v.is_finite()));
    assert!(
        (energy - zero).abs() < 1e-12 * zero.abs(),
        "{energy} against {zero}"
    );
    // The second derivatives take the same path.
    let (_, _, hessian) = xc::point_hessian_meta(point(sud)).unwrap();
    assert!(hessian.iter().flatten().all(|v| v.is_finite()));
    // A contraction that is negative by more than rounding is not a gradient field.
    let error = xc::point_partials(
        mandacaru_models::Semilocal::parse("r2scan").unwrap(),
        point(-0.6 * (suu + sdd)),
        false,
    )
    .expect_err("a genuinely negative contraction must raise")
    .to_string();
    assert!(error.contains("must be nonnegative"), "{error}");
}

#[test]
fn meta_gga_roots_satisfy_the_dense_and_sum_rule_identities() {
    // V3 and V4 for r2SCAN with the current-density term of tau~: A - B is
    // the gap plus -2 int (v_tau / n) j^ia . j^jb, symmetric and not diagonal, so the Casida
    // roots are those of the paired problem and V4 takes its general form
    // sum_n omega_n mu_n^2 = 2 d^T (A - B) d.
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0, 1]);
    let state = reference(&integrals, "r2scan");
    let response = Response::new(&integrals, &state, Spin::Singlet, Kernel::Adiabatic).unwrap();
    let n = response.dimension();
    let (sum, difference) = dense(&response);
    let delta = DMatrix::from_diagonal(&DVector::from_column_slice(response.delta()));
    let current = &difference - &delta;
    eprintln!(
        "r2SCAN: current-density part of A - B {:.3e} (largest entry), asymmetry {:.1e}",
        current.amax(),
        (&current - current.transpose()).amax()
    );
    assert!(current.amax() > 1e-6, "the current-density term vanishes");
    assert!((&current - current.transpose()).amax() < 1e-12 * current.amax().max(1.));
    let root = symmetric_root(&difference);
    let (squares, _) = real_eigen(&root * &sum * &root).unwrap();
    let casida = excitations(
        &integrals,
        &state,
        &request(n, Approximation::Casida, Spin::Singlet),
    )
    .unwrap();
    for (k, e) in casida.energies.iter().enumerate() {
        assert!((e - squares[k].sqrt()).abs() < 1e-10, "Casida root {k}");
    }
    let d = dipole_blocks(&integrals, &response);
    for axis in 0..3 {
        let weighted: f64 = casida
            .energies
            .iter()
            .zip(&casida.transition_dipoles)
            .map(|(w, mu)| w * mu[axis] * mu[axis])
            .sum();
        let x = d[axis].clone();
        let general = 2. * x.dot(&(&difference * &x));
        assert!(
            (weighted - general).abs() < 1e-9 * general.abs().max(1e-8),
            "axis {axis}: {weighted} vs {general}"
        );
    }
}

/// The share of the +U term in the response to the trial change the V1 test applies: the largest
/// occupied-empty entry of the +U potential of that change over the largest entry of the kernel.
/// The +U potential is linear in the occupations, so it is the builder's Fock change with the
/// shell less the same without it, exactly.
fn hubbard_share(
    with: &MolecularIntegrals,
    plain: &MolecularIntegrals,
    state: &MeanField,
    spin: Spin,
) -> f64 {
    let response = Response::new(with, state, spin, Kernel::Adiabatic).unwrap();
    let (o, v) = (response.occupied(), response.virtual_orbitals());
    let c = response.orbitals();
    let y = response.matrix(trial(o * v, 0.731).as_slice());
    let change = c.columns(0, o) * &y * c.columns(o, v).transpose();
    let change = (&change + change.transpose()).map(|x| C64::new(x, 0.));
    let part = linear_fock_change(with, state, spin, &change)
        - linear_fock_change(plain, state, spin, &change);
    let part = c.columns(0, o).transpose() * part.map(|z| z.re) * c.columns(o, v);
    let kernel = response
        .symmetric_kernel(&DMatrix::from_column_slice(
            o * v,
            1,
            trial(o * v, 0.731).as_slice(),
        ))
        .unwrap();
    part.amax() / kernel.amax()
}
/// [`hubbard_share`] of the unrestricted response.
fn unrestricted_hubbard_share(
    with: &MolecularIntegrals,
    plain: &MolecularIntegrals,
    state: &MeanField,
) -> f64 {
    let response = Unrestricted::new(with, state, Kernel::Adiabatic).unwrap();
    let y = trial(response.dimension(), 0.731);
    let blocks = response.matrices(y.as_slice());
    let changes: Vec<DMatrix<C64>> = (0..2)
        .map(|s| {
            let (o, v) = response.channel(s);
            let c = response.orbitals(s);
            let d = c.columns(0, o) * &blocks[s] * c.columns(o, v).transpose();
            (&d + d.transpose()).map(|x| C64::new(x, 0.))
        })
        .collect();
    let with_shell = linear_spin_fock_change(with, state, &changes);
    let without = linear_spin_fock_change(plain, state, &changes);
    let kernel = response
        .symmetric_kernel(&DMatrix::from_column_slice(y.len(), 1, y.as_slice()))
        .unwrap();
    let part = (0..2).fold(0f64, |top, s| {
        let (o, v) = response.channel(s);
        let c = response.orbitals(s);
        let p = (&with_shell[s] - &without[s]).map(|z| z.re);
        top.max((c.columns(0, o).transpose() * p * c.columns(o, v)).amax())
    });
    part / kernel.amax()
}
/// The smallest share of the +U part of a kernel a +U test accepts.
const MIN_HUBBARD_SHARE: f64 = 1e-3;
/// The smallest +U kernel entry (Hartree) the closed-form tests accept: measurably nonzero,
/// where the synthetic hydrogen d shell this replaces gave 3e-12.
const MIN_HUBBARD_KERNEL: f64 = 1e-5;

#[test]
fn the_hubbard_kernel_is_a_measurable_part_of_a_stable_response() {
    // V1 for +U, both forms: restricted singlet and triplet, and the unrestricted CuH+, each with
    // a guard that the +U part is a measurable share of the kernel.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (plain, electrons) = copper_hydride(&ctx, None);
    for (form, u, j) in [("dudarev", 20., 0.), ("liechtenstein", 20., 3.)] {
        let (integrals, _) = copper_hydride(&ctx, Some((form, u, j)));
        assert!(integrals.corrections.as_ref().unwrap().hubbard.is_some());
        let state = integrals
            .kohn_sham("lda", [electrons / 2, electrons / 2], false, &options())
            .unwrap();
        assert!(state.converged);
        for spin in [Spin::Singlet, Spin::Triplet] {
            let share = hubbard_share(&integrals, &plain, &state, spin);
            println!("{form} {spin:?}: +U share of the kernel {share:.3e}");
            assert!(
                share > MIN_HUBBARD_SHARE,
                "{form} {spin:?}: +U share {share:e}"
            );
            check_symmetric_channel(&integrals, &state, spin, &format!("{form} {spin:?}"));
        }
        let cation = unrestricted_reference(&integrals, "lda", [electrons / 2, electrons / 2 - 1]);
        let share = unrestricted_hubbard_share(&integrals, &plain, &cation);
        println!("{form} CuH+: +U share of the kernel {share:.3e}");
        assert!(share > MIN_HUBBARD_SHARE, "{form} CuH+: +U share {share:e}");
        check_unrestricted_channel(&integrals, &cation, &format!("{form} CuH+"));
    }
}

#[test]
fn the_hubbard_kernel_has_the_dudarev_antisymmetric_channel() {
    // V1b for +U, against the closed form: the Dudarev potential is u_eff (1/2 - n), so along an
    // imaginary Hermitian change iA of the occupations its change is -u_eff i A, and the A - B
    // kernel is -u_eff P_o A P_v^T with A = P_o^T y P_v - (P_o^T y P_v)^T, P = C^T Q.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (integrals, electrons) = copper_hydride(&ctx, Some(("dudarev", 20., 0.)));
    let state = integrals
        .kohn_sham("lda", [electrons / 2, electrons / 2], false, &options())
        .unwrap();
    assert!(state.converged);
    let model = integrals
        .corrections
        .as_ref()
        .unwrap()
        .hubbard
        .as_ref()
        .unwrap()
        .clone();
    for spin in [Spin::Singlet, Spin::Triplet] {
        let response = Response::new(&integrals, &state, spin, Kernel::Adiabatic).unwrap();
        let (o, v) = (response.occupied(), response.virtual_orbitals());
        let c = response.orbitals();
        let y = trial(o * v, 0.53);
        let ym = response.matrix(y.as_slice());
        let kernel = response
            .antisymmetric_kernel(&DMatrix::from_column_slice(o * v, 1, y.as_slice()))
            .unwrap();
        let kernel = response.matrix(kernel.column(0).as_slice());
        let mut expected = DMatrix::<f64>::zeros(o, v);
        for shell in &model.shells {
            let (po, pv) = (
                c.columns(0, o).transpose() * &shell.q,
                c.columns(o, v).transpose() * &shell.q,
            );
            let x = po.transpose() * &ym * &pv;
            expected -= &po * (&x - x.transpose()) * pv.transpose() * shell.u_eff();
        }
        println!("{spin:?}: +U antisymmetric kernel {:.3e}", expected.amax());
        assert!(
            expected.amax() > MIN_HUBBARD_KERNEL,
            "{spin:?}: the +U antisymmetric kernel {:e} is too small to test",
            expected.amax()
        );
        assert!(
            (&kernel - &expected).amax() < 1e-12 * expected.amax(),
            "{spin:?}"
        );
    }
}

#[test]
fn hubbard_roots_satisfy_the_dense_and_sum_rule_identities() {
    // V3 and V4 with +U: A - B carries the +U antisymmetric channel, and the sum rule holds with it.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (integrals, electrons) = copper_hydride(&ctx, Some(("liechtenstein", 20., 3.)));
    let state = integrals
        .kohn_sham("lda", [electrons / 2, electrons / 2], false, &options())
        .unwrap();
    assert!(state.converged);
    let response = Response::new(&integrals, &state, Spin::Singlet, Kernel::Adiabatic).unwrap();
    let n = response.dimension();
    let (sum, difference) = dense(&response);
    let delta = DMatrix::from_diagonal(&DVector::from_column_slice(response.delta()));
    println!(
        "A - B differs from the gap by {:.3e}",
        (&difference - &delta).amax()
    );
    assert!(
        (&difference - &delta).amax() > MIN_HUBBARD_KERNEL,
        "A - B carries the +U term"
    );
    let (tda, _) = real_eigen((&sum + &difference) * 0.5).unwrap();
    let root = symmetric_root(&difference);
    let (squares, _) = real_eigen(&root * &sum * &root).unwrap();
    let found = excitations(
        &integrals,
        &state,
        &request(n, Approximation::TammDancoff, Spin::Singlet),
    )
    .unwrap();
    for (k, e) in found.energies.iter().enumerate() {
        assert!((e - tda[k]).abs() < 1e-10, "TDA root {k}");
    }
    let casida = excitations(
        &integrals,
        &state,
        &request(n, Approximation::Casida, Spin::Singlet),
    )
    .unwrap();
    for (k, e) in casida.energies.iter().enumerate() {
        assert!((e - squares[k].sqrt()).abs() < 1e-10, "Casida root {k}");
    }
    let d = dipole_blocks(&integrals, &response);
    for axis in 0..3 {
        let weighted: f64 = casida
            .energies
            .iter()
            .zip(&casida.transition_dipoles)
            .map(|(w, mu)| w * mu[axis] * mu[axis])
            .sum();
        let exact = 2. * d[axis].dot(&(&difference * &d[axis]));
        assert!(
            (weighted - exact).abs() < 1e-9 * exact.abs().max(1e-8),
            "axis {axis}"
        );
    }
}

/// The transition density as a field (`Excitations::transition_field`): sampled on the
/// integration grid, its moment plus the PAW one-center dipole is the root's transition dipole,
/// its integral plus the one-center charge vanishes (the orbitals are orthogonal in the PAW
/// metric), and `2/3 omega |mu|^2` of that dipole is the root's oscillator strength. Library water
/// (`lda-sr`, a spin-adapted singlet: `sqrt(2) T`), NH2 unrestricted (`T_alpha + T_beta`) and H2 in
/// the minimal all-electron basis (the field alone, no one-center part).
#[test]
fn the_transition_density_field_carries_the_transition_dipole_and_the_strength() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let check =
        |label: &str, integrals: &MolecularIntegrals, state: &MeanField, request: &Request| {
            let found = excitations(integrals, state, request).unwrap();
            let mut worst = [0f64; 3];
            for root in 0..found.energies.len() {
                let field = found
                    .transition_field(integrals, root, None, &integrals.grid)
                    .unwrap();
                let mu = found.transition_dipoles[root];
                let dipole: [f64; 3] =
                    std::array::from_fn(|i| field.moment[i] + field.augmentation_dipole[i]);
                let size = mu.iter().map(|x| x * x).sum::<f64>().sqrt();
                let miss = (0..3).map(|i| (dipole[i] - mu[i]).abs()).fold(0., f64::max);
                let charge = (field.integral + field.augmentation_charge).abs();
                let strength =
                    2. / 3. * found.energies[root] * dipole.iter().map(|x| x * x).sum::<f64>();
                let f = found.oscillator_strengths[root];
                println!(
                "{label} root {root}: omega {:.6} Ha, |mu| {size:.6e}, dipole miss {miss:.3e}, \
                 field charge {:.3e} + one-center {:.3e} = {charge:.3e}, one-center dipole \
                 {:.3e}, f {f:.6e} against {strength:.6e}, norm {:.4e}",
                found.energies[root],
                field.integral,
                field.augmentation_charge,
                field.augmentation_dipole.iter().map(|x| x.abs()).fold(0., f64::max),
                field.norm
            );
                worst[0] = worst[0].max(miss);
                worst[1] = worst[1].max(charge);
                worst[2] = worst[2].max((strength - f).abs() / f.max(1e-6));
            }
            println!(
                "{label}: worst dipole miss {:.3e} e Bohr, charge {:.3e}, strength {:.3e}",
                worst[0], worst[1], worst[2]
            );
            assert!(
                worst[0] < 1e-10 && worst[1] < 1e-10 && worst[2] < 1e-9,
                "{label}: {worst:?}"
            );
            found
        };
    let water = library_water(&ctx, "lda-sr");
    let state = water.kohn_sham("lda", [4, 4], false, &options()).unwrap();
    assert!(state.converged);
    let singlet = check(
        "water singlet",
        &water,
        &state,
        &request(4, Approximation::Casida, Spin::Singlet),
    );
    assert!(singlet.oscillator_strengths.iter().any(|f| *f > 1e-3));
    let triplet = excitations(
        &water,
        &state,
        &request(2, Approximation::TammDancoff, Spin::Triplet),
    )
    .unwrap();
    assert!(triplet
        .transition_field(&water, 0, None, &water.grid)
        .is_err());
    let spatial = triplet
        .transition_field(&water, 0, Some(0), &water.grid)
        .unwrap();
    assert!((spatial.integral + spatial.augmentation_charge).abs() < 1e-10);
    let amidogen = library_amidogen(&ctx, "lda-sr");
    let open = unrestricted_reference(&amidogen, "lda", [4, 3]);
    check(
        "NH2 unrestricted",
        &amidogen,
        &open,
        &unrestricted_request(3, Approximation::TammDancoff),
    );
    let hydrogen = gaussian_hydrogen(&ctx);
    let state = reference(&hydrogen, "lda");
    let found = check(
        "H2 Gaussian",
        &hydrogen,
        &state,
        &request(1, Approximation::TammDancoff, Spin::Singlet),
    );
    let field = found
        .transition_field(&hydrogen, 0, None, &hydrogen.grid)
        .unwrap();
    assert!(field.augmentation_charge == 0. && field.augmentation_dipole == [0.; 3]);
}

/// V13, the one-electron limit: with one electron CIS is full configuration interaction and
/// TDHF adds nothing (`J - K` of the electron with itself cancels), so on H2+ run unrestricted
/// Hartree-Fock both give every root as an eigenvalue of the bare one-electron operator the SCF
/// diagonalizes (`MolecularIntegrals::one`, orthonormal frame) less its lowest. Synthetic PAW H2+
/// and H2+ in the minimal all-electron basis.
#[test]
fn one_electron_cis_and_tdhf_roots_are_the_one_electron_spectrum() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    for (label, integrals) in [
        ("PAW", paw_hydrogen(&ctx, &[0, 1])),
        ("NAO-AE", hydrogen(&ctx)),
    ] {
        let m = integrals.m();
        let one = DMatrix::from_row_slice(m, m, integrals.one.as_slice());
        let (levels, _) = real_eigen((&one + one.transpose()) * 0.5).unwrap();
        let state = unrestricted_reference(&integrals, "uhf", [1, 0]);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let found = excitations(
                &integrals,
                &state,
                &unrestricted_request(m - 1, approximation),
            )
            .unwrap();
            let worst = found
                .energies
                .iter()
                .zip(&levels[1..])
                .map(|(w, e)| (w - (e - levels[0])).abs())
                .fold(0f64, f64::max);
            println!(
                "V13 {label} H2+ {}: {} roots, lowest {:.10} Ha against {:.10}, worst miss {worst:.2e}",
                approximation.name(),
                found.energies.len(),
                found.energies[0],
                levels[1] - levels[0]
            );
            assert!(worst < 1e-8, "{label} {approximation:?}: {worst:e}");
        }
    }
}

/// The state of the aligned water (C2v) on the grid of `spacing` Angstrom: closed-shell
/// Hartree-Fock (`"rhf"`) or LDA (`"lda"`), or the spin-polarized LDA cation (`"ulda"`).
fn aligned_water_state(
    ctx: &Context,
    spacing: f64,
    method: &str,
) -> (MolecularIntegrals, MeanField) {
    let base = aligned_water(ctx, spacing);
    let state = if method == "lda" {
        base.kohn_sham(method, [5, 5], false, &options())
    } else if method == "ulda" {
        // The doublet cation (5 alpha and 4 beta electrons) from the symmetric starts: the closed
        // shell is unstable to a spin-flipped solution in this minimal basis (its unrestricted
        // Tamm-Dancoff problem has a negative root), and the third guess of an unrestricted run
        // (HOMO and LUMO mixed by 0.3 rad, opposite in the spins) breaks the mirrors.
        let scf = ScfOptions {
            guesses: 2,
            ..options()
        };
        base.kohn_sham("lda", [5, 4], true, &scf)
    } else {
        base.mean_field(method, [5, 5], &options())
    }
    .unwrap();
    assert!(state.converged);
    (base, state)
}

/// The same request solved by irrep and over every transition.
fn both_ways(
    base: &MolecularIntegrals,
    state: &MeanField,
    mut request: Request,
) -> (Excitations, Excitations) {
    assert_eq!(request.irrep_blocks, Blocking::Auto);
    let blocked = excitations(base, state, &request).unwrap();
    assert!(blocked.symmetry.blocked, "{}", blocked.symmetry.summary());
    request.irrep_blocks = Blocking::Off;
    let whole = excitations(base, state, &request).unwrap();
    (blocked, whole)
}

/// The deterministic work of the two solves: the operator applied by irrep forms fewer
/// orbital-pair products than the whole one (`Excitations::products`), by the factor printed, and
/// takes no more applications; its whole-grid passes (`Excitations::work`, the probes included) are
/// printed beside them, and fall where the reference has a grid kernel.
fn assert_less_work(label: &str, blocked: &Excitations, whole: &Excitations) {
    let factor = whole.products as f64 / blocked.products as f64;
    println!(
        "{label}: pair products blocked {} whole {} (factor {factor:.2}); applications blocked {} whole {}; grid passes blocked {} whole {}, lanes {} and {}",
        blocked.products,
        whole.products,
        blocked.applications,
        whole.applications,
        blocked.work.passes,
        whole.work.passes,
        blocked.work.lanes,
        whole.work.lanes
    );
    assert!(blocked.products > 0 && whole.products > 0, "{label}");
    assert!(blocked.products < whole.products, "{label}");
    assert!(blocked.applications <= whole.applications, "{label}");
    assert!(blocked.work.passes <= whole.work.passes, "{label}");
    assert!(blocked.work.lanes <= whole.work.lanes, "{label}");
}

fn report(label: &str, found: &Excitations) {
    let s = &found.symmetry;
    println!(
        "{label}: blocked {} | {} | applications {} iterations {} | labels {:?} | impurity max {:.2e}\n    roots {:?}",
        s.blocked,
        s.summary(),
        found.applications,
        found.iterations,
        s.labels,
        s.impurity.iter().copied().fold(0f64, f64::max),
        found.energies
    );
}

/// The roots of the C2v water solved one irrep at a time are the roots of the solve over every
/// transition, the lowest `n` overall as before, for the Tamm-Dancoff and the Casida problem; every
/// root carries the irrep its amplitudes live in. On this water the ten transitions fall in
/// blocks of 4, 4, 1 and 1, so the 1 + 1 blocks and the cut of the merged roots are exercised.
#[test]
fn irrep_blocked_roots_equal_the_unblocked_roots_and_carry_their_irreps() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        // Tamm-Dancoff on Hartree-Fock, Casida on the LDA reference.
        for (approximation, method) in [
            (Approximation::TammDancoff, "rhf"),
            (Approximation::Casida, "lda"),
        ] {
            let (base, state) = aligned_water_state(&ctx, 0.20, method);
            for wanted in [6, 2] {
                let tag = format!("{} {method} n={wanted}", approximation.name());
                let (blocked, whole) =
                    both_ways(&base, &state, request(wanted, approximation, Spin::Singlet));
                report(&format!("{tag} blocked"), &blocked);
                report(&format!("{tag} whole  "), &whole);
                assert_less_work(&tag, &blocked, &whole);
                if wanted == 6 {
                    // The default request is `Auto`, which applies the operator by irrep when it
                    // can: the same solve as the required one.
                    let asked = request(wanted, approximation, Spin::Singlet);
                    assert_eq!(asked.irrep_blocks, Blocking::Auto, "{tag}");
                    let auto = excitations(&base, &state, &asked).unwrap();
                    assert!(auto.symmetry.blocked, "{tag}: {}", auto.symmetry.summary());
                    assert_eq!(auto.products, blocked.products, "{tag}");
                    assert_eq!(auto.energies, blocked.energies, "{tag}");
                }
                let (b, w) = (&blocked.symmetry, &whole.symmetry);
                assert!(b.blocked && b.reason.is_none(), "{tag}: {}", b.summary());
                assert!(!w.blocked && w.labeled(), "{tag}: {}", w.summary());
                assert_eq!(b.subgroup, "C2v");
                // The lowest n overall, completed to multiplets, as the solve over every
                // transition.
                assert_eq!(blocked.energies.len(), whole.energies.len(), "{tag}");
                assert_eq!(
                    (blocked.requested, blocked.added),
                    (whole.requested, whole.added)
                );
                assert!(blocked.energies.len() >= wanted);
                for (k, (x, y)) in blocked.energies.iter().zip(&whole.energies).enumerate() {
                    assert!((x - y).abs() < 1e-10, "{tag} root {k}: {x} against {y}");
                }
                assert!(blocked.energies.windows(2).all(|p| p[0] <= p[1]));
                // The ten transitions of 5 occupied x 2 empty orbitals, by irrep.
                let mut sizes: Vec<usize> = b.transitions.iter().map(|(_, n)| *n).collect();
                sizes.sort_unstable();
                assert_eq!(
                    sizes.iter().sum::<usize>(),
                    10,
                    "{tag}: {:?}",
                    b.transitions
                );
                assert!(sizes.len() >= 2, "{tag}: {:?}", b.transitions);
                if method == "rhf" {
                    assert_eq!(sizes, [1, 1, 4, 4], "{tag}: {:?}", b.transitions);
                }
                assert_eq!(b.transitions, w.transitions);
                // Labels: one per root, an irrep of C2v, pure whichever way the root was solved,
                // and the same irrep from either solve.
                assert_eq!(b.labels.len(), blocked.energies.len());
                for (k, (x, y)) in b.labels.iter().zip(&w.labels).enumerate() {
                    assert!(["A1", "A2", "B1", "B2"].contains(&x.as_str()), "{tag}: {x}");
                    assert_eq!(x, y, "{tag} root {k}");
                    assert!(b.impurity[k] < 1e-12, "{tag} root {k}: {:e}", b.impurity[k]);
                    assert!(
                        w.impurity[k] < IRREP_PURITY,
                        "{tag} root {k}: {:e}",
                        w.impurity[k]
                    );
                }
                // A2 is not a dipole irrep of C2v: no root of it is bright.
                for (k, label) in b.labels.iter().enumerate() {
                    if label == "A2" {
                        assert!(blocked.oscillator_strengths[k] < 1e-8, "{tag} root {k}");
                    }
                }
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A molecule whose orbitals have no irrep signature (the water turned off the grid axes, so
/// that the grid does not keep its mirrors) is solved over every transition, with the reason in
/// the record and no labels.
#[test]
fn a_water_without_orbital_signatures_is_solved_whole_and_says_why() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = crate::point_group_support::tilted_water(&ctx, 0.20, 0.3);
        let state = base.mean_field("rhf", [5, 5], &options()).unwrap();
        assert!(state.converged);
        {
            let asked = excitations(
                &base,
                &state,
                &request(4, Approximation::TammDancoff, Spin::Singlet),
            )
            .unwrap();
            report("coarse tda whole", &asked);
            let s = &asked.symmetry;
            assert!(
                !s.labeled() && !s.blocked && s.labels.is_empty(),
                "{}",
                s.summary()
            );
            let reason = s.reason.as_deref().unwrap();
            assert!(reason.contains("no irrep signature"), "{reason}");
            assert!(s.summary().starts_with("unavailable ("), "{}", s.summary());
            // The roots are checked against the dense eigenvalues of the assembled operator.
            let response = Response::new(&base, &state, Spin::Singlet, Kernel::Adiabatic).unwrap();
            let (sum, difference) = dense(&response);
            let (levels, _) = real_eigen((&sum + &difference) * 0.5).unwrap();
            for (k, x) in asked.energies.iter().enumerate() {
                assert!(
                    (x - levels[k]).abs() < 1e-9,
                    "root {k}: {x} against {}",
                    levels[k]
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The unrestricted operator labels and blocks its two spin channels in one subgroup: the water
/// cation (spin-polarized LDA, 5 alpha and 4 beta electrons, from the symmetric starts) gives the
/// same roots by irrep and over every transition.
#[test]
fn irrep_blocked_unrestricted_roots_equal_the_unblocked_roots() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let (base, state) = aligned_water_state(&ctx, 0.20, "ulda");
        assert!(state.method == mandacaru_models::spin::SpinRep::Unrestricted);
        let (blocked, whole) = both_ways(
            &base,
            &state,
            unrestricted_request(4, Approximation::TammDancoff),
        );
        report("ulda tda blocked", &blocked);
        report("ulda tda whole  ", &whole);
        assert_less_work("ulda tda", &blocked, &whole);
        let (b, w) = (&blocked.symmetry, &whole.symmetry);
        assert!(b.blocked && !w.blocked, "{} | {}", b.summary(), w.summary());
        assert_eq!(b.subgroup, "C2v");
        assert_eq!(blocked.energies.len(), whole.energies.len());
        for (x, y) in blocked.energies.iter().zip(&whole.energies) {
            assert!((x - y).abs() < 1e-10, "{x} against {y}");
        }
        assert_eq!(b.labels.len(), blocked.energies.len());
        assert!(b.impurity.iter().all(|&e| e < 1e-12));
        assert!(
            w.impurity.iter().all(|&e| e < IRREP_PURITY),
            "{:?}",
            w.impurity
        );
        assert_eq!(b.labels, w.labels);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn float32_linear_response_matches_float64() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
        [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.35 / 0.529177210903; 3], false, false).unwrap();

    fn run<R: mandacaru_molecular::real::MolecularReal>(
        ctx: &Context,
        geometry: &Geometry,
        grid: &SpatialGrid,
    ) -> Excitations<R> {
        let integrals = MolecularIntegrals::<R>::new_in(
            ctx,
            geometry.clone(),
            grid.clone(),
            crate::basis_specs::NAO_SZ,
            "spectral",
            None,
        )
        .unwrap();
        let state = integrals
            .kohn_sham("pbe", [1, 1], false, &options())
            .unwrap();
        assert!(state.converged);
        excitations(
            &integrals,
            &state,
            &Request {
                num_states: 1,
                approximation: Approximation::Casida,
                spin: Some(Spin::Singlet),
                coupling: Kernel::Adiabatic,
                tolerance: 1e-8,
                max_iterations: 100,
                irrep_blocks: Blocking::Auto,
            },
        )
        .unwrap()
    }

    let e64 = run::<f64>(&ctx, &geometry, &grid);
    let e32 = run::<f32>(&ctx, &geometry, &grid);
    assert_eq!(e64.energies.len(), e32.energies.len());
    for (a, b) in e64.energies.iter().zip(&e32.energies) {
        assert!(
            (a - f64::from(*b)).abs() < 1e-4,
            "float32 excitation {b} vs float64 {a}"
        );
    }
}

#[test]
fn non_aufbau_stationary_reference_tda_matches_dense_hessian() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let integrals = paw_hydrogen(&ctx, &[0]);
    let mut non_aufbau = reference(&integrals, "lda");
    // Minimal two-orbital H2 (sigma_g, sigma_u*): swapping HOMO and LUMO gives a stationary
    // non-aufbau determinant because inversion symmetry keeps F(D) diagonal in {sigma_g, sigma_u*}.
    let c0 = non_aufbau.coefficients[0].clone();
    let mut swapped = DMatrix::<C64>::zeros(2, 2);
    swapped.column_mut(0).copy_from(&c0.column(1));
    swapped.column_mut(1).copy_from(&c0.column(0));
    let occ = swapped.column(0);
    let d_non_aufbau = occ * occ.adjoint() * C64::new(2., 0.);
    non_aufbau.coefficients = vec![swapped.clone()];
    non_aufbau.densities = vec![d_non_aufbau.clone()];
    let f = reference_fock(&integrals, &non_aufbau, &[d_non_aufbau])
        .unwrap()
        .remove(0);
    let f_mo = swapped.adjoint() * &f * &swapped;
    assert!(
        f_mo[(0, 1)].norm() < 1e-12,
        "non-aufbau determinant must be stationary"
    );
    let e0 = f_mo[(0, 0)].re;
    let e1 = f_mo[(1, 1)].re;
    assert!(e0 > e1, "expected aufbau inversion, got e0={e0}, e1={e1}");
    non_aufbau.energies = vec![vec![e0, e1]];
    non_aufbau.aufbau_inversion = Some(e0 - e1);

    let op = Response::new(&integrals, &non_aufbau, Spin::Singlet, Kernel::Adiabatic).unwrap();
    let mut x = DMatrix::<f64>::zeros(1, 1);
    x[(0, 0)] = 1.0;
    let ax = op.resonant(&x).unwrap();
    let dense_eig = ax[(0, 0)];

    let Err(err) = excitations(
        &integrals,
        &non_aufbau,
        &Request {
            num_states: 1,
            approximation: Approximation::TammDancoff,
            spin: Some(Spin::Singlet),
            coupling: Kernel::Adiabatic,
            tolerance: 1e-12,
            max_iterations: 50,
            irrep_blocks: Blocking::Off,
        },
    ) else {
        panic!("expected non-positive root error on non-aufbau reference");
    };
    let msg = err.to_string();
    let expected = format!("{dense_eig:.6e}");
    assert!(
        msg.contains("non-positive root") && msg.contains(&expected),
        "expected instability guard with dense root {expected}, got: {msg}"
    );
}
