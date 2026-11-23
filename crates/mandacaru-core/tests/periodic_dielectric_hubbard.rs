//! DFT+U in the frequency-domain dielectric function of a crystal (`periodic::optics::momentum`,
//! `dielectric`, `bse`; `DFTU_CRPA_PLAN.md` Wave F4, item F4-2), on Zn + H2 in a cubic cell (a
//! closed 3d shell with U = 3 eV, off every inversion center, integer occupations):
//!
//! - RD2.1: the one-center velocity `i [V_U, r]` (`momentum::hubbard_velocity`) is the field
//!   derivative of the gauge-transformed operator `exp(-i A.r) V_U exp(i A.r)`, built from the
//!   projectors times their gauge phase (`phased_projections`), by central differences at two
//!   steps and their Richardson value, for the collinear operator and for a spinor-shaped one;
//!   the bands' momentum gains exactly the Hermitized `c^dagger v c` of it; and the first moment
//!   of the dielectric function (the f-sum rule of the engine's band sum) holds with +U;
//! - RD2.2: the +U dielectric function with local fields (Dyson equation, `kernel="hartree"`)
//!   equals the Woodbury oracle `bse::coupled_tensor` and the production coupling form with the
//!   screened direct term off (gate E1, the +U rows carried by both).
//!
//! Needs `MANDACARU_PAW_PATH`.
mod berry_support;
mod setup_shells_support;

use berry_support::*;
use mandacaru_core::{
    periodic::{
        bloch_mesh::MeshIndex,
        hubbard::OpticalKernel,
        optics::{
            bse::{coupled_tensor, operator, Request as Bethe, Spin},
            dielectric::{dielectric, pairs, Kernel, Pairs, Request},
            momentum::{
                band_momenta, band_momenta_with_hubbard, diamagnetic_sum, hubbard_operator,
                hubbard_velocity, one_center_momentum,
            },
        },
        setup::{pulay::Mesh, spheres::phased_projections, PeriodicSetup},
        wannier::sampling::Frame,
    },
    quantum::C64,
    Context,
};
use nalgebra::{DMatrix, Vector3};
use std::f64::consts::PI;

/// `C(A) O C(A)^dagger` of the projections `C(A)` (`m x p`) under the vector potential `field`:
/// `exp(-i A.r) V exp(i A.r)` of the separable `V = sum |p_i> O_ij <p_j|` in the Bloch basis. A
/// spinor-shaped `operator` (`2p x 2p`) gives the `2m x 2m` spin-major matrix block by block.
fn gauge_term(
    ctx: &Context,
    setup: &PeriodicSetup,
    k: [f64; 3],
    field: [f64; 3],
    operator: &DMatrix<C64>,
    spinor: bool,
) -> DMatrix<C64> {
    let (m, p) = (setup.shells.functions(), setup.projectors.len());
    let buffer = phased_projections(
        ctx,
        &setup.shells,
        &setup.lattice,
        &[k],
        &setup.projectors,
        field,
    )
    .unwrap();
    let c = DMatrix::from_row_slice(m, p, buffer.as_slice());
    if !spinor {
        return &c * operator * c.adjoint();
    }
    let mut out = DMatrix::<C64>::zeros(2 * m, 2 * m);
    for s in 0..2 {
        for t in 0..2 {
            let block = operator.view((s * p, t * p), (p, p));
            out.view_mut((s * m, t * m), (m, m))
                .copy_from(&(&c * block * c.adjoint()));
        }
    }
    out
}

/// The Richardson value of the central differences of `gauge_term` along `axis` at the steps
/// `2e-3` and `1e-3`, and the two differences' own relative distances to `analytic`.
fn field_derivative(
    ctx: &Context,
    setup: &PeriodicSetup,
    k: [f64; 3],
    axis: usize,
    operator: &DMatrix<C64>,
    spinor: bool,
    analytic: &DMatrix<C64>,
) -> (DMatrix<C64>, [f64; 3]) {
    let step = |a: f64| {
        let along = |sign: f64| std::array::from_fn(|i| if i == axis { sign * a } else { 0. });
        (gauge_term(ctx, setup, k, along(1.), operator, spinor)
            - gauge_term(ctx, setup, k, along(-1.), operator, spinor))
            / C64::new(2. * a, 0.)
    };
    let (coarse, fine) = (step(2e-3), step(1e-3));
    let richardson = (&fine * C64::new(4., 0.) - &coarse) / C64::new(3., 0.);
    let scale = analytic.camax();
    let distances = [
        (&coarse - analytic).camax(),
        (&fine - analytic).camax(),
        (&richardson - analytic).camax(),
    ]
    .map(|x| x / scale);
    (richardson, distances)
}

/// A Hermitian `2p x 2p` operator with complex off-diagonal spin blocks, coupling the projectors
/// of one atom only (as `V_U` does), in closed form.
fn spinor_shaped_operator(setup: &PeriodicSetup) -> DMatrix<C64> {
    let p = setup.projectors.len();
    let raw = DMatrix::from_fn(2 * p, 2 * p, |i, j| {
        if setup.projectors[i % p].atom != setup.projectors[j % p].atom {
            return C64::new(0., 0.);
        }
        let x = (7 * i + 3 * j) as f64;
        C64::new((0.37 * x).sin(), (0.91 * x + 0.5).cos())
    });
    (&raw + raw.adjoint()) * C64::new(0.5, 0.)
}

/// RD2.1: the +U velocity `i [V_U, r]` of `momentum::hubbard_velocity` is the derivative of the
/// gauge-transformed +U operator along the vector potential. The finite-field oracle is that of
/// the spin-orbit velocity (`periodic_dielectric.rs`): the projections `C(A)` carry the gauge
/// phase `exp(-i A.(r - R_p))` (`phased_projections`), so `C(A) O C(A)^dagger` is
/// `exp(-i A.r) V_U exp(i A.r)`, and `d/dA` of it is `i [V_U, r]` because `V_U` acts inside each
/// atom. Checked at a k-point of no symmetry, element by element in the basis and between the
/// bands (`c^dagger v c`, the part `band_momenta_with_hubbard` adds to `P`), at the template's
/// `1e-8`. The anchors tie the oracle to the SCF: at zero field the term is built from the
/// Hamiltonian's own projections at that k (`C(0)` equals the point's `projections`), the
/// operator is the converged Hermitian one, and the band coefficients are those of the raw basis
/// (`c^dagger S c = 1`), the metric `add_basis_term` assumes. The spinor branch of
/// `hubbard_velocity` takes an explicit operator, so a spinor-shaped synthetic one covers it
/// against the block-wise oracle.
#[test]
#[ignore = "slow: 33 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_dielectric_hubbard -- --ignored --exact the_hubbard_velocity_is_the_field_derivative_of_the_gauge_transformed_operator"]
fn the_hubbard_velocity_is_the_field_derivative_of_the_gauge_transformed_operator() {
    let solved = solve(&zinc_dihydrogen());
    let (ctx, setup) = (&solved.ctx, &*solved.setup);
    assert!(solved.state.hubbard_energy.is_some(), "the +U term is on");
    let sampler = solved.sampler();
    let fractional = [0.13, 0.27, 0.41];
    let k: [f64; 3] = (sampler.reciprocal * Vector3::from(fractional)).into();
    let (op, spinor) = hubbard_operator(&solved.crystal, &solved.state, 0)
        .expect("an active +U crystal has its operator");
    assert!(!spinor);
    let (m, p) = (setup.shells.functions(), setup.projectors.len());
    assert_eq!(op.shape(), (p, p));
    let largest = op.camax();
    let hermitian_operator = (op - op.adjoint()).camax() / largest;
    assert!(
        largest > 0. && hermitian_operator < 1e-12,
        "{hermitian_operator:e}"
    );
    let analytic = hubbard_velocity(ctx, setup, k, op, false).unwrap();
    let points = setup.matrices_at(ctx, &[fractional], &[1.]).unwrap();
    let own = &points[0].projections;
    let zero = gauge_term(ctx, setup, k, [0.; 3], op, false);
    let same = (&zero - own * op * own.adjoint()).camax() / zero.camax();
    let bands: Vec<usize> = (0..solved.crystal.bands()).collect();
    let frame = Frame::from_point(&solved.crystal, &solved.state, &points[0], 0, &bands).unwrap();
    let c = &frame.coefficients;
    let metric = (c.adjoint() * &points[0].overlap * c - DMatrix::<C64>::identity(m, m)).camax();
    let one_center = one_center_momentum(ctx, setup).unwrap();
    let grid_mesh = Mesh::new(ctx, &setup.grid).unwrap();
    let plain = band_momenta(ctx, setup, &grid_mesh, &frame, k, &one_center).unwrap();
    let with = band_momenta_with_hubbard(
        ctx,
        setup,
        &grid_mesh,
        &frame,
        k,
        &one_center,
        Some((op, false)),
    )
    .unwrap();
    let mut worst = [0f64; 3];
    for axis in 0..3 {
        let v = analytic[axis].clone();
        let (richardson, basis) = field_derivative(ctx, setup, k, axis, op, false, &v);
        let banded = c.adjoint() * &richardson * c;
        let expected = (&banded + banded.adjoint()) * C64::new(0.5, 0.);
        let wired =
            ((&with.matrices[axis] - &plain.matrices[axis]) - &expected).camax() / expected.camax();
        let hermitian = (&v - v.adjoint()).camax() / v.camax();
        eprintln!(
            "Zn+H2 +U axis {axis}: largest |v_U| {:.6e}; field difference against it, steps \
             2e-3 / 1e-3 / Richardson {:.2e} / {:.2e} / {:.2e} (relative); momentum gained by \
             the bands against c^dagger v c {wired:.2e}; anti-Hermitian {hermitian:.1e}",
            v.camax(),
            basis[0],
            basis[1],
            basis[2]
        );
        worst = [
            worst[0].max(basis[2]),
            worst[1].max(wired),
            worst[2].max(hermitian),
        ];
    }
    eprintln!(
        "Zn+H2 +U: largest |O| {largest:.6e}, anti-Hermitian {hermitian_operator:.1e}; C(0) O C(0)^dagger \
         against the point's own projections {same:.2e}; c^dagger S c - 1 {metric:.2e}"
    );
    assert!(worst[0] < 1e-8, "{worst:?}");
    assert!(worst[1] < 1e-8, "{worst:?}");
    assert!(worst[2] < 1e-14, "{worst:?}");
    assert!(metric < 1e-10, "{metric:e}");
    assert!(same < 1e-12, "{same:e}");
    // The spinor branch: a synthetic Hermitian spin-major operator against the block-wise oracle.
    let shaped = spinor_shaped_operator(setup);
    let spinor_velocity = hubbard_velocity(ctx, setup, k, &shaped, true).unwrap();
    let mut spinor_worst = [0f64; 2];
    for axis in 0..3 {
        let v = spinor_velocity[axis].clone();
        let (_, distances) = field_derivative(ctx, setup, k, axis, &shaped, true, &v);
        let hermitian = (&v - v.adjoint()).camax() / v.camax();
        eprintln!(
            "spinor-shaped axis {axis}: largest |v| {:.6e}; Richardson {:.2e}; anti-Hermitian \
             {hermitian:.1e}",
            v.camax(),
            distances[2]
        );
        spinor_worst = [
            spinor_worst[0].max(distances[2]),
            spinor_worst[1].max(hermitian),
        ];
    }
    assert!(spinor_worst[0] < 1e-8, "{spinor_worst:?}");
    assert!(spinor_worst[1] < 1e-14, "{spinor_worst:?}");
}

/// The `1 / z` coefficient of `chi0` between the head rows and the rows `first..first + count` of
/// the columns of `pairs`: `W_{r a} = lim z chi0_{r a}(z) = (g w / Omega) sum_t [rho_vc(r)
/// conj(rho_vc(a)) - rho_cv(r) conj(rho_cv(a))]` (`r` the row, `a` the head axis).
fn wing(pairs: &Pairs, first: usize, count: usize) -> DMatrix<C64> {
    let mut out = DMatrix::<C64>::zeros(count, 3);
    for t in 0..pairs.energies.len() {
        let (forward, backward) = (pairs.column(t, false), pairs.column(t, true));
        for r in 0..count {
            for a in 0..3 {
                out[(r, a)] += (forward[first + r] * forward[a].conj()
                    - backward[first + r] * backward[a].conj())
                    * pairs.scale();
            }
        }
    }
    out
}

/// The high-frequency correction to the first moment from the head-to-(local field, +U) wings:
/// `Omega W_{0,rest}^dagger K_rest W_{rest,0}`, the diagonal `a a` of its local-field part
/// (`K = 4 pi / |G|^2`) and of its +U part (`K = Omega / g` times the singlet kernel). `W` is
/// [`wing`]; `chi_{0,rest}(z) = W_{rest,0}^dagger-like / z` by the Hermiticity of `chi0` on the
/// imaginary axis, so the part is `Omega sum W_{g a}^* K_{g g'} W_{g' a}` (real).
fn wing_corrections(pairs: &Pairs, kernel: &OpticalKernel) -> ([f64; 3], [f64; 3]) {
    let nb = pairs.vectors.len();
    let wings = wing(pairs, 3, nb + kernel.size);
    let left = |g: usize, a: usize| wings[(g, a)].conj();
    let local: [f64; 3] = std::array::from_fn(|a| {
        (0..nb)
            .map(|g| {
                let c = pairs.coulomb()[g];
                (left(g, a) * wings[(g, a)]).re * c * c
            })
            .sum::<f64>()
            * pairs.volume
    });
    let scale = pairs.volume / pairs.degeneracy();
    let hubbard: [f64; 3] = std::array::from_fn(|a| {
        let mut sum = C64::new(0., 0.);
        for u in 0..kernel.size {
            for w in 0..kernel.size {
                sum += left(nb + u, a) * kernel.singlet[(u, w)] * wings[(nb + w, a)];
            }
        }
        sum.re * scale * pairs.volume
    });
    (local, hubbard)
}

/// RD2.1, the f-sum rule with +U. Derivation. The engine's first moment is `eps -> 1 - 4 pi N^{ab}
/// / (Omega z^2)` with `N^{ab}` the band sum of the transitions' own momentum `P`, which carries
/// the velocity `i [V_U, r]`; that part is unchanged in form, and the independent-particle tensor
/// obeys the plain gate (`periodic_dielectric.rs`, `1e-4`) with `P` including `i [V_U, r]`. With
/// the adiabatic +U kernel the Dyson equation adds `chibar_00 = chi0_00 + chi0_{0,R} K_R
/// (1 - chi0_{R,R} K_R)^-1 chi0_{R,0}`, `R` the local-field and +U rows. The wings of `chi0`
/// between the head and a row `r` are `W_r / z + O(1 / z^3)`, `W_r = (g w / Omega) sum_t [rho_vc(r)
/// rho_vc(head)^* - rho_cv(r) rho_cv(head)^*]` (the first-order change of the amplitude `r`
/// under a vector potential at fixed basis, the same response that makes the static `N_dia` of a
/// +U crystal a self-consistent one; `periodic_realtime.rs`), and `chi0_{R,R} = O(1 / z)`, so
/// `(1 - chi0 K)^-1 = 1` at the order `1 / z^2`. The plain rule has no `1 / z` wings for the
/// local-field rows (time reversal on a mesh closed under `-k`), but the +U amplitudes of one
/// atom's shell do not cancel off an inversion center, so the +U kernel adds
/// `N^{ab}_U = Omega W_{0,U}^dagger K_U W_{U,0}` to the first moment, `K_U` the kernel's singlet
/// block times `Omega / g`. The correct rule is `eps -> 1 - 4 pi (N + N_U) / (Omega z^2)`; the gate
/// holds the Hartree tensor with +U to it at `z = 2000 i` and `4000 i` at `2e-6` relative (the
/// observed residual is about `3e-7`), tighter than the plain `1e-4` because `N_U / N` is only
/// about `1e-4` on xx and `4e-4` on yy and zz: at `1e-4` the plain rule would still pass on xx.
/// The sign is fixed by the kernel: for Dudarev with `J = 0`, one shell, unpolarized and not
/// spinor, the singlet block is `-U_eff` times the identity (`V_m = U_eff (1/2 - n_m)` is linear
/// in the occupations, `dV / dn = -U_eff`), so `N_U^{aa} = Omega^2 / g W_a^dagger (-U_eff 1) W_a =
/// -U_eff Omega^2 / g sum_r |W_{r a}|^2` is negative on every axis, and the gate asserts both the
/// anchor `||singlet + U_eff 1|| < 1e-8` (read from the kernel, independent of the Dyson solve),
/// the sign, and that the measured shift `moment - N` equals `N_U` to 1 percent of itself. The
/// plain `N` is printed beside the rule and its miss is far above `2e-6` on every axis (not
/// asserted). The local-field part of the same sum is zero by time reversal (asserted). A second route to `N^{xx}` (the
/// band sum of the same frame's `band_momenta_with_hubbard`, assembled here transition by
/// transition) equals the engine's `sum_rule` and `diamagnetic_sum`; and the sum with the
/// velocity `i [V_U, r]` left out of `P` is printed beside it, so the +U share is seen to be
/// nonzero.
#[test]
#[ignore = "slow: 39 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_dielectric_hubbard -- --ignored --exact the_first_moment_holds_with_the_hubbard_velocity_in_the_momentum"]
fn the_first_moment_holds_with_the_hubbard_velocity_in_the_momentum() {
    let solved = solve(&zinc_dihydrogen());
    let (ctx, setup) = (&solved.ctx, &*solved.setup);
    assert!(solved.state.hubbard_energy.is_some(), "the +U term is on");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let occupied = (solved.crystal.electrons / 2.).round() as usize;
    let one_center = one_center_momentum(ctx, setup).unwrap();
    let grid_mesh = Mesh::new(ctx, &setup.grid).unwrap();
    let degeneracy = sampler.degeneracy();
    let all = vec![(0..solved.crystal.bands()).collect::<Vec<usize>>()];
    // `N^{xx}` from `P` with and without `i [V_U, r]`, at the one mesh point (Gamma).
    let mut band_sums = [0f64; 2];
    sampler
        .visit(&mesh, &all, |_, frame| {
            let hubbard = hubbard_operator(&solved.crystal, &solved.state, 0);
            assert!(hubbard.is_some());
            let with = band_momenta_with_hubbard(
                ctx,
                setup,
                &grid_mesh,
                &frame,
                [0.; 3],
                &one_center,
                hubbard,
            )?;
            let without = band_momenta(ctx, setup, &grid_mesh, &frame, [0.; 3], &one_center)?;
            let levels = frame.energies.as_slice();
            for (to, momenta) in band_sums.iter_mut().zip([&with, &without]) {
                for v in 0..occupied {
                    for c in occupied..levels.len() {
                        *to += degeneracy * 2. * momenta.matrices[0][(c, v)].norm_sqr()
                            / (levels[c] - levels[v]);
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    let engine = diamagnetic_sum(&sampler, &mesh, [1., 0., 0.]).unwrap();
    let hubbard_kernel = solved
        .crystal
        .hubbard
        .as_ref()
        .unwrap()
        .optical_kernel(&solved.crystal)
        .unwrap();
    // Dudarev with J = 0 on one unpolarized collinear shell: the singlet kernel is -U_eff 1.
    let u_eff = 3. / 27.211386245988;
    let anchor = (&hubbard_kernel.singlet
        + DMatrix::<C64>::identity(hubbard_kernel.size, hubbard_kernel.size) * C64::new(u_eff, 0.))
    .norm();
    eprintln!(
        "Zn+H2 +U singlet kernel: {} rows, ||singlet + U_eff 1|| = {anchor:.3e} (U_eff {u_eff:.10} Ha)",
        hubbard_kernel.size
    );
    assert!(anchor < 1e-8, "{anchor:e}");
    for kernel in [Kernel::Independent, Kernel::Hartree] {
        let mut request = Request::new(vec![0.], 0., kernel);
        request.cutoff = 2.;
        let pairs = pairs(&sampler, &mesh, &request).unwrap();
        let (local, hubbard) = if kernel == Kernel::Hartree {
            wing_corrections(&pairs, &hubbard_kernel)
        } else {
            ([0.; 3], [0.; 3])
        };
        let plain: [f64; 3] = std::array::from_fn(|a| pairs.sum_rule[a][a]);
        let rule: [f64; 3] = std::array::from_fn(|a| plain[a] + local[a] + hubbard[a]);
        for top in [2e3, 4e3] {
            let far = pairs.tensor(C64::new(0., top)).unwrap();
            let moment: [f64; 3] =
                std::array::from_fn(|a| (far[a][a].re - 1.) * pairs.volume * top * top / (4. * PI));
            eprintln!(
                "Zn+H2 +U {} at z = {top} i: first moment {moment:.8?}; band sum N {plain:.8?}; \
                 local-field wings [{}], +U wings [{}]; rule N + wings \
                 {rule:.8?}; {} +U rows",
                kernel.name(),
                local.map(|x| format!("{x:.3e}")).join(" "),
                hubbard.map(|x| format!("{x:.3e}")).join(" "),
                pairs.rows - 3 - pairs.vectors.len()
            );
            // The Hartree tensor with +U is held to 2e-6 (the plain rule's miss there is of the
            // order of N_U / N); the independent tensor keeps the plain gate's 1e-4.
            let tolerance = if kernel == Kernel::Hartree {
                2e-6
            } else {
                1e-4
            };
            let miss = |reference: &[f64; 3]| -> String {
                (0..3)
                    .map(|a| format!("{:.3e}", (moment[a] - reference[a]).abs() / reference[a]))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let shift: Vec<String> = (0..3)
                .map(|a| {
                    let share = (moment[a] - plain[a] - hubbard[a]).abs() / hubbard[a].abs();
                    format!("{share:.3e}")
                })
                .collect();
            eprintln!(
                "Zn+H2 +U {} at z = {top} i: rule miss [{}] (gate {tolerance:e}); the plain N \
                 alone misses by [{}] (not asserted); shift against N_U [{}]",
                kernel.name(),
                miss(&rule),
                miss(&plain),
                shift.join(" ")
            );
            for a in 0..3 {
                assert!(
                    (moment[a] - rule[a]).abs() < tolerance * rule[a],
                    "{} {a} at {top}: {} against {}",
                    kernel.name(),
                    moment[a],
                    rule[a]
                );
                if kernel == Kernel::Hartree {
                    assert!(hubbard[a] < 0., "N_U is negative for Dudarev: {hubbard:?}");
                    assert!(
                        (moment[a] - plain[a] - hubbard[a]).abs() < 1e-2 * hubbard[a].abs(),
                        "{a} at {top}: shift {} against N_U {}",
                        moment[a] - plain[a],
                        hubbard[a]
                    );
                }
            }
        }
        let second = (pairs.sum_rule[0][0] - band_sums[0]).abs() / band_sums[0];
        let third = (engine.total - band_sums[0]).abs() / band_sums[0];
        let share = (band_sums[0] - band_sums[1]) / band_sums[0];
        eprintln!(
            "Zn+H2 +U {}: N^xx engine {:.10}, frame band sum {:.10} ({second:.1e}), \
             diamagnetic_sum {:.10} ({third:.1e}); without i [V_U, r] {:.10}, the +U share \
             {share:+.3e}",
            kernel.name(),
            pairs.sum_rule[0][0],
            band_sums[0],
            engine.total,
            band_sums[1]
        );
        assert!(second < 1e-10 && third < 1e-10, "{second:e} {third:e}");
        assert!(share.abs() > 1e-6, "the +U velocity is dead: {share:e}");
        if kernel == Kernel::Hartree {
            let largest = (0..3)
                .map(|a| hubbard[a].abs() / plain[a])
                .fold(0., f64::max);
            assert!(largest > 1e-4, "the +U wing is dead: {largest:e}");
            assert!(
                (0..3).all(|a| local[a].abs() < 1e-6 * plain[a]),
                "{local:?}"
            );
        }
    }
}

/// RD2.2: gate E1 with +U. With the screened direct term off (`Kernel::Hartree`: the exchange
/// and the adiabatic +U kernel, `Independent` would drop the +U rows), the Dyson equation of
/// `dielectric` is the full coupled equation solved by Woodbury (`bse::coupled_tensor`), at the
/// plain gate's `1e-10`; both read the same columns, whose rows must therefore hold the +U
/// amplitudes beyond the head and the local-field vectors.
#[test]
#[ignore = "slow: 36 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_dielectric_hubbard -- --ignored --exact the_coupled_equation_with_the_hubbard_kernel_is_the_local_field_dyson_equation"]
fn the_coupled_equation_with_the_hubbard_kernel_is_the_local_field_dyson_equation() {
    let solved = solve(&zinc_dihydrogen());
    assert!(solved.state.hubbard_energy.is_some(), "the +U term is on");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let mut optical = Request::new(vec![0., 0.1, 0.25, 0.4], 0.05, Kernel::Hartree);
    optical.cutoff = 2.;
    let columns = pairs(&sampler, &mesh, &optical).unwrap();
    let hubbard_rows = columns.rows - 3 - columns.vectors.len();
    let reference = dielectric(&sampler, &mesh, &optical).unwrap();
    let coupled: Vec<_> = optical
        .frequencies
        .iter()
        .map(|w| coupled_tensor(&columns, C64::new(*w, 0.05)).unwrap())
        .collect();
    let difference = worst(&coupled, &reference.tensor);
    let independent = dielectric(
        &sampler,
        &mesh,
        &Request::new(vec![0.], 0.05, Kernel::Independent),
    )
    .unwrap();
    eprintln!(
        "E1 Zn+H2 +U ({} transitions, {} vectors, {hubbard_rows} +U rows): coupled against Dyson \
         {difference:.2e}; eps_xx(0.05 i) Dyson {:.6}, coupled {:.6}; independent {:.6}",
        columns.energies.len(),
        columns.vectors.len(),
        reference.tensor[0][0][0],
        coupled[0][0][0],
        independent.tensor[0][0][0]
    );
    assert!(hubbard_rows > 0, "the columns carry no +U rows");
    assert!(difference < 1e-10, "{difference:e}");
}

/// RD2.2 for the production coupling form: with the exchange and the +U kernel alone its tensor,
/// summed over every eigenpair of `L^dagger diag(1, -1) L`, is the Dyson equation with local
/// fields and the Woodbury oracle (the `1e-9` of the plain gate); its lowest root lies at or
/// below the Tamm-Dancoff one. The +U blocks of `bse::operator` (`hubbard_block`) are read here.
#[test]
#[ignore = "slow: 32 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_dielectric_hubbard -- --ignored --exact the_coupling_form_with_the_hubbard_kernel_is_the_dyson_equation"]
fn the_coupling_form_with_the_hubbard_kernel_is_the_dyson_equation() {
    let solved = solve(&zinc_dihydrogen());
    assert!(solved.state.hubbard_energy.is_some(), "the +U term is on");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let mut optical = Request::new(vec![0., 0.1, 0.25, 0.4], 0.05, Kernel::Hartree);
    optical.cutoff = 2.;
    let reference = dielectric(&sampler, &mesh, &optical).unwrap();
    let columns = pairs(&sampler, &mesh, &optical).unwrap();
    let mut request = Bethe::new(Kernel::Hartree, Spin::Singlet);
    request.cutoff = 2.;
    request.coupling = true;
    let op = operator(&sampler, &mesh, &request).unwrap();
    let all = op.coupled().unwrap();
    let ours: Vec<_> = optical
        .frequencies
        .iter()
        .map(|w| op.tensor(&all, C64::new(*w, 0.05)))
        .collect();
    let oracle: Vec<_> = optical
        .frequencies
        .iter()
        .map(|w| coupled_tensor(&columns, C64::new(*w, 0.05)).unwrap())
        .collect();
    request.coupling = false;
    let tda = operator(&sampler, &mesh, &request)
        .unwrap()
        .dense()
        .unwrap();
    let symmetry = op.coupling.as_ref().unwrap().symmetry;
    let (dyson, woodbury) = (worst(&ours, &reference.tensor), worst(&ours, &oracle));
    eprintln!(
        "E1 coupling form, Zn+H2 +U ({} transitions): against Dyson {dyson:.2e}, against the \
         Woodbury oracle {woodbury:.2e}; B symmetric to {symmetry:.1e}; lowest {:.10} Ha \
         (Tamm-Dancoff {:.10})",
        op.energies.len(),
        all.energies[0],
        tda.energies[0]
    );
    assert!(dyson < 1e-9, "{dyson:e}");
    assert!(woodbury < 1e-9, "{woodbury:e}");
    assert!(all.energies[0] <= tda.energies[0] + 1e-12);
}

/// The largest relative difference of two tensor lists over every frequency and element, against
/// the first element of the second.
fn worst(a: &[[[C64; 3]; 3]], b: &[[[C64; 3]; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| {
            (0..3)
                .flat_map(move |i| (0..3).map(move |j| (x[i][j] - y[i][j]).norm() / y[0][0].norm()))
        })
        .fold(0f64, f64::max)
}
