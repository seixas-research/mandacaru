//! The analytic force of a variational state on the PAW-LCAO supercell, oracle first.
//!
//! The oracle of the fixed-density force is the central difference, under a collective displacement of one
//! primitive atom (every image of it moves with it, the only motion a supercell of the crystal
//! has), of the energy at fixed raw-AO densities: `E(P; R) = tr(P h(R)) + 1/2 P P (ab|cd)(R) -
//! 1/4 P P (ac|bd)(R) + E_nuc(R)` with the Hamiltonian of the displaced crystal setup. Its
//! closure: the relaxed RHF force equals it less the overlap term,
//! `dE_RHF/dR = dE/dR|_P - tr(W dS/dR)`, `W = P F P / 2` the energy-weighted density (raw AOs).
//! Needs `MANDACARU_PAW_PATH`.
use crate::paw_supercell_support;

use mandacaru_math::{Context, C64};
use mandacaru_molecular::{
    periodic::paw::metric_gradient, periodic::paw::one_body_gradient,
    periodic::paw::two_body_energies, periodic::paw::two_body_gradient,
    periodic::paw::PawSupercell, ScfOptions,
};
use mandacaru_periodic::{
    setup::PeriodicSetup, solver::bare_hamiltonian, wannier::downfold::basis::hartree_fock_onsite,
};
use mandacaru_quantum::ModelProblem;
use nalgebra::DMatrix;
use paw_supercell_support::{
    cells_of, closed_shell_energy, displaced, hydrogen_chain_cell, lithium_hydride_cell,
    nitrogen_chain_cell, raw_atomic_orbitals,
};

/// The setup with its primitive atom `atom` (and every image) moved by `shift` (Bohr).
fn moved(ctx: &Context, setup: &PeriodicSetup, atom: usize, shift: [f64; 3]) -> PeriodicSetup {
    let mut fractional = setup.fractional().unwrap();
    let step = setup.lattice.try_inverse().unwrap() * nalgebra::Vector3::from(shift);
    for a in 0..3 {
        fractional[atom][a] += step[a];
    }
    setup.with_positions(ctx, &fractional).unwrap()
}

/// A symmetric supercell matrix that is not positive (a relaxed density need not be).
fn symmetric(size: usize, seed: f64, diagonal: f64) -> DMatrix<f64> {
    DMatrix::from_fn(size, size, |a, b| {
        let (i, j) = (a.min(b) as f64, a.max(b) as f64);
        0.3 * (seed * (7. * i + 3. * j + 1.)).sin() + if a == b { diagonal } else { 0. }
    })
}

/// The one-body explicit derivative of the PAW-LCAO
/// supercell at a fixed raw-AO density `P` and energy-weighted density `W` (both symmetric, not
/// positive) is the crystal's force engines at the mesh points (`one_body_gradient`), on s and p
/// functions (the N2 chain: the complex harmonics `U` count). The
/// convention first: `sum_k (1/N) Re tr[D(k) h(k)]` with the mesh crystal's own bare operator and
/// one-center operator equals `tr(P h)` of the folded supercell, and the same for `S`, on a
/// (3,1,1) mesh (points off the time-reversal-invariant ones, so the phase and the side of `U`
/// count). Then, per term group, against central differences of the folded supercell's own
/// matrices under a collective displacement (Richardson of 4, 2, 1 mBohr): `tr(P h) + E_ions`
/// against the `D` pass, `tr(W S)` against the `W` pass less the ions' pass (zero densities), the
/// ions' `E_ions` against that pass.
fn one_body_sweep(
    cases: Vec<(&str, paw_supercell_support::Primitive, [usize; 3])>,
    components: Option<&[(usize, usize)]>,
    steps: &[f64],
    tolerance: f64,
) {
    let ctx = Context::new(Some(4), 1 << 30).unwrap();
    for (name, cell, mesh) in cases {
        let setup = cells_of(&ctx, "lda-sr", false, &cell, 1, [0.; 3]);
        let base = PawSupercell::new(&ctx, &setup, mesh).unwrap();
        let count = base.n_cells();
        let size = base.overlap.nrows();
        let rotation = (&base.harmonics - DMatrix::<C64>::identity(base.m, base.m)).norm();
        println!(
            "{name}: {} functions per cell, |U - 1| = {rotation:.3}",
            base.m
        );
        if name == "N2 chain" {
            assert!(
                rotation > 0.5,
                "the p fixture has no complex harmonics to rotate"
            );
        }
        let p = symmetric(size, 0.37, 0.5);
        let w = symmetric(size, 0.61, -0.2);
        let zero = DMatrix::<f64>::zeros(size, size);
        // The convention, against the mesh crystal's own operators.
        let crystal = setup
            .with_kpoints(&ctx, &base.kpoints, &vec![1. / count as f64; count])
            .unwrap()
            .build(&ctx)
            .unwrap();
        let onsite = hartree_fock_onsite(&crystal).unwrap();
        let (folded_p, folded_w) = (
            base.fold_density(&p).unwrap(),
            base.fold_density(&w).unwrap(),
        );
        let (mut one, mut overlap) = (0f64, 0f64);
        for (k, point) in crystal.points.iter().enumerate() {
            let h = bare_hamiltonian(&crystal, point).unwrap()
                + &point.projections * &onsite * point.projections.adjoint();
            let trace = |a: &DMatrix<C64>, b: &DMatrix<C64>| (a * b).trace().re / count as f64;
            one += trace(&folded_p[k], &h);
            overlap += trace(&folded_w[k], &point.overlap);
        }
        let (one_gap, overlap_gap) = (
            (one - p.dot(&base.one_body)).abs(),
            (overlap - w.dot(&base.overlap)).abs(),
        );
        println!("{name} {mesh:?}: convention tr(P h) {:.12} gap {one_gap:.1e}, tr(W S) {:.12} gap {overlap_gap:.1e}", p.dot(&base.one_body), w.dot(&base.overlap));
        assert!(
            one_gap < 1e-11 && overlap_gap < 1e-11,
            "{name}: {one_gap:e} {overlap_gap:e}"
        );
        // The derivative, term group by term group.
        let one_body = one_body_gradient(&ctx, &setup, mesh, &p, &zero).unwrap();
        let weighted = one_body_gradient(&ctx, &setup, mesh, &zero, &w).unwrap();
        // The ions' terms do not depend on the densities: the pass at zero densities is them alone.
        let ions = one_body_gradient(&ctx, &setup, mesh, &zero, &zero)
            .unwrap()
            .gradient();
        let (dh, ds) = (one_body.gradient(), weighted.gradient());
        let mut worst = 0f64;
        let atoms = setup.centers.len();
        let every: Vec<(usize, usize)> = (0..atoms)
            .flat_map(|a| (0..3).map(move |x| (a, x)))
            .collect();
        for &(atom, axis) in components.unwrap_or(&every) {
            {
                let (mut e1, mut es, mut ei) = (Vec::new(), Vec::new(), Vec::new());
                for &step in steps {
                    let mut sides = Vec::new();
                    for sign in [1., -1.] {
                        let mut shift = [0.; 3];
                        shift[axis] = sign * step;
                        let cells =
                            PawSupercell::new(&ctx, &moved(&ctx, &setup, atom, shift), mesh)
                                .unwrap();
                        sides.push((
                            p.dot(&cells.one_body) + cells.ions,
                            w.dot(&cells.overlap),
                            cells.ions,
                        ));
                    }
                    e1.push((sides[0].0 - sides[1].0) / (2. * step));
                    es.push((sides[0].1 - sides[1].1) / (2. * step));
                    ei.push((sides[0].2 - sides[1].2) / (2. * step));
                }
                // Richardson levels (the step error is even in h): the last of the deepest level.
                let richardson = |v: &[f64]| {
                    let mut level = v.to_vec();
                    let mut factor = 4.;
                    while level.len() > 1 {
                        level = level
                            .windows(2)
                            .map(|w| (factor * w[1] - w[0]) / (factor - 1.))
                            .collect();
                        factor *= 4.;
                    }
                    level[0]
                };
                let (fd1, fds, fdi) = (richardson(&e1), richardson(&es), richardson(&ei));
                let overlap_term = ds[atom][axis] - ions[atom][axis];
                let (miss1, misss, missi) = (
                    (dh[atom][axis] - fd1).abs(),
                    (overlap_term + fds).abs(),
                    (ions[atom][axis] - fdi).abs(),
                );
                println!(
                    "{name} atom {atom} axis {axis}: d[tr(P h) + E_ions] analytic {:+.12} oracle {fd1:+.12} miss {miss1:.1e} (first two central differences differ {:.1e}); -d tr(W S) analytic {overlap_term:+.12} oracle {:+.12} miss {misss:.1e}; d E_ions analytic {:+.12} oracle {fdi:+.12} miss {missi:.1e}",
                    dh[atom][axis], (e1[0] - e1[1]).abs(), -fds, ions[atom][axis]
                );
                worst = worst.max(miss1).max(misss).max(missi);
            }
        }
        for (term, values) in one_body.terms() {
            let largest = values.iter().flatten().fold(0f64, |a, v| a.max(v.abs()));
            if largest > 0. {
                println!("{name} term {term}: largest {largest:.3e}");
            }
        }
        println!("{name}: worst miss {worst:.2e} Ha/Bohr");
        assert!(worst < tolerance, "{name}: {worst:e}");
    }
}

/// The convention and one component of the derivative on the H2 chain (3,1,1) at 4, 2, 1 mBohr.
#[test]
fn the_one_body_derivative_of_a_paw_supercell_is_the_crystal_engines_at_the_mesh() {
    one_body_sweep(
        vec![("H2 chain", hydrogen_chain_cell(), [3, 1, 1])],
        Some(&[(0, 0)]),
        &[4e-3, 2e-3, 1e-3],
        1e-9,
    );
}

/// The convention alone (no displaced supercell) on LiH (2,1,1): two unlike atoms per cell.
#[test]
fn the_one_body_convention_of_a_paw_supercell_holds_for_lithium_hydride() {
    one_body_sweep(
        vec![("LiH", lithium_hydride_cell(), [2, 1, 1])],
        Some(&[]),
        &[4e-3, 2e-3, 1e-3],
        1e-9,
    );
}

/// The convention alone on the N2 chain (3,1,1): p functions, the complex harmonics `U` count.
#[test]
fn the_one_body_convention_of_a_paw_supercell_holds_for_a_nitrogen_chain() {
    one_body_sweep(
        vec![("N2 chain", nitrogen_chain_cell(), [3, 1, 1])],
        Some(&[]),
        &[4e-3, 2e-3, 1e-3],
        1e-9,
    );
}

/// The fixed-density oracle on the H2 chain (2, 1, 1): the fixed-density central differences at 8, 4, 2 and
/// 1 mBohr, their Richardson levels (the step error is `h^2`), and the closure against the
/// relaxed RHF central difference through the overlap term.
#[test]
fn the_fixed_density_oracle_of_a_paw_supercell_converges_and_closes_the_rhf_force() {
    let ctx = Context::new(Some(4), 1 << 30).unwrap();
    let mesh = [2, 1, 1];
    let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let base = displaced(&ctx, &setup, mesh, 0, [0.; 3]);
    let n = base.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let rhf = base.mean_field("rhf", [n / 2, n / 2], &options).unwrap();
    let raw = &base.lowdin * rhf.coefficients[0].map(|v| v.re);
    let occupied = raw.columns(0, n / 2);
    let p: DMatrix<f64> = occupied * occupied.transpose() * 2.;
    let (_, h, eri) = raw_atomic_orbitals(&base);
    let m = h.nrows();
    let fock = DMatrix::from_fn(m, m, |a, b| {
        h[(a, b)]
            + (0..m * m)
                .map(|cd| {
                    let (c, d) = (cd / m, cd % m);
                    p[(c, d)]
                        * (eri[(a * m + b) * m * m + cd]
                            - 0.5 * eri[(a * m + c) * m * m + b * m + d])
                })
                .sum::<f64>()
    });
    let w = &p * fock * &p * 0.5;
    let steps = [8e-3, 4e-3, 2e-3, 1e-3];
    let mut net = [0f64; 3];
    for (atom, axis) in [(0, 0), (0, 1), (1, 0)] {
        let (mut fixed, mut relaxed, mut overlap) = (Vec::new(), Vec::new(), Vec::new());
        for &step in &steps {
            let mut sides = Vec::new();
            for sign in [1., -1.] {
                let mut shift = [0.; 3];
                shift[axis] = sign * step;
                let moved = displaced(&ctx, &setup, mesh, atom, shift);
                let (s, h, eri) = raw_atomic_orbitals(&moved);
                let state = moved.mean_field("rhf", [n / 2, n / 2], &options).unwrap();
                assert!(state.converged);
                sides.push((
                    closed_shell_energy(&h, &eri, moved.nuclear, &p),
                    state.electronic_energy + moved.nuclear,
                    w.dot(&s),
                ));
            }
            let central =
                |f: fn(&(f64, f64, f64)) -> f64| (f(&sides[0]) - f(&sides[1])) / (2. * step);
            fixed.push(central(|v| v.0));
            relaxed.push(central(|v| v.1));
            overlap.push(central(|v| v.2));
        }
        let richardson =
            |v: &[f64]| -> Vec<f64> { v.windows(2).map(|w| (4. * w[1] - w[0]) / 3.).collect() };
        let (fixed1, relaxed1, overlap1) = (
            richardson(&fixed),
            richardson(&relaxed),
            richardson(&overlap),
        );
        let fixed2 = richardson(&fixed1);
        let last = fixed1.len() - 1;
        let resolution = (fixed1[last] - fixed1[last - 1]).abs();
        let closure = (relaxed1[last] - (fixed1[last] - overlap1[last])).abs();
        println!(
            "atom {atom} axis {axis}: fixed density {fixed:.10?}, Richardson {fixed1:.10?}, second {fixed2:.10?}; relaxed RHF {relaxed1:.10?}; overlap term {overlap1:.10?}; resolution {resolution:.2e}, closure {closure:.2e} Ha/Bohr"
        );
        if axis == 0 {
            net[0] += fixed1[last];
        }
        assert!(resolution < 1e-8, "atom {atom} axis {axis}: {resolution:e}");
        assert!(closure < 1e-7, "atom {atom} axis {axis}: {closure:e}");
    }
    println!(
        "net fixed-density derivative along x (both atoms): {:.3e} Ha/Bohr",
        net[0]
    );
}

/// Richardson levels of central differences at halving steps (the step error is even in h): the
/// last value of the deepest level.
fn richardson(values: &[f64]) -> f64 {
    let mut level = values.to_vec();
    let mut factor = 4.;
    while level.len() > 1 {
        level = level
            .windows(2)
            .map(|w| (factor * w[1] - w[0]) / (factor - 1.))
            .collect();
        factor *= 4.;
    }
    level[0]
}

/// The derivative functions of the PAW-LCAO supercell (the Bloch slopes of the moving atom's
/// functions, the projections' `P_X G_C - G_C Q_X`) as extra modes of the pair engine carry the
/// overlap's own derivative: `M[d a, b] + M[a, d b]` of the pair densities' metric against
/// central differences of the folded overlap under a collective displacement, element by element;
/// the `G = 0` charge block (the compensation charges' monopoles through `B_c`) against the same;
/// the sampled Bloch sums against the crystal's. One call checks the primitive atoms `atoms` along
/// the Cartesian `axes` (a displaced supercell costs one to two seconds and each component needs
/// six of them, so a test takes the components that fit its time budget).
fn derivative_functions_sweep(
    name: &str,
    cell: paw_supercell_support::Primitive,
    mesh: [usize; 3],
    atoms: &[usize],
    axes: &[usize],
) {
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    let steps = [4e-3, 2e-3, 1e-3];
    let setup = cells_of(&ctx, "lda-sr", false, &cell, 1, [0.; 3]);
    let base = PawSupercell::new(&ctx, &setup, mesh).unwrap();
    let size = base.overlap.nrows();
    let frame = DMatrix::<f64>::identity(size, size);
    let mut worst = (0f64, 0f64, 0f64);
    for &atom in atoms {
        let (metric, charge, samples) = metric_gradient(&ctx, &setup, mesh, &frame, atom).unwrap();
        worst.2 = worst.2.max(samples);
        for &axis in axes {
            let mut differences = Vec::new();
            for &step in &steps {
                let mut shift = [0.; 3];
                shift[axis] = step;
                let plus = PawSupercell::new(&ctx, &moved(&ctx, &setup, atom, shift), mesh)
                    .unwrap()
                    .overlap;
                shift[axis] = -step;
                let minus = PawSupercell::new(&ctx, &moved(&ctx, &setup, atom, shift), mesh)
                    .unwrap()
                    .overlap;
                differences.push((plus - minus) / (2. * step));
            }
            let oracle = DMatrix::from_fn(size, size, |a, b| {
                richardson(&differences.iter().map(|d| d[(a, b)]).collect::<Vec<_>>())
            });
            let (mut miss, mut charge_miss, mut imaginary) = (0f64, 0f64, 0f64);
            for a in 0..size {
                for b in 0..size {
                    miss = miss.max((metric[axis][(a, b)].re - oracle[(a, b)]).abs());
                    charge_miss = charge_miss.max((charge[axis][(a, b)].re - oracle[(a, b)]).abs());
                    imaginary = imaginary.max(metric[axis][(a, b)].im.abs());
                }
            }
            println!(
                "{name} {mesh:?} atom {atom} axis {axis}: |dS| largest {:.3e}, metric miss {miss:.2e}, charge miss {charge_miss:.2e}, imaginary {imaginary:.1e} (first two differences {:.1e} apart)",
                oracle.amax(),
                (&differences[0] - &differences[1]).amax()
            );
            worst.0 = worst.0.max(miss);
            worst.1 = worst.1.max(charge_miss);
        }
    }
    println!(
        "{name}: worst metric miss {:.2e}, charge miss {:.2e}, sampled Bloch sums gap {:.1e}",
        worst.0, worst.1, worst.2
    );
    assert!(
        worst.2 < 1e-12,
        "{name}: the sampled Bloch sums are not the crystal's: {:e}",
        worst.2
    );
    assert!(worst.0 < 1e-9, "{name}: {:e}", worst.0);
}

/// [`derivative_functions_sweep`] on s functions, the first atom of the H2 chain on a (3,1,1) mesh.
#[test]
fn the_derivative_functions_of_a_paw_supercell_carry_the_overlap_derivative_of_the_first_s_atom() {
    derivative_functions_sweep(
        "H2 chain",
        hydrogen_chain_cell(),
        [3, 1, 1],
        &[0],
        &[0, 1, 2],
    );
}

/// [`derivative_functions_sweep`] on s functions, the second atom of the H2 chain on a (3,1,1)
/// mesh.
#[test]
fn the_derivative_functions_of_a_paw_supercell_carry_the_overlap_derivative_of_the_second_s_atom() {
    derivative_functions_sweep(
        "H2 chain",
        hydrogen_chain_cell(),
        [3, 1, 1],
        &[1],
        &[0, 1, 2],
    );
}

/// [`derivative_functions_sweep`] on p functions (complex harmonics), both atoms of the N2 chain
/// on a (2,1,1) mesh, moved along the first Cartesian axis.
#[test]
fn the_derivative_functions_of_a_paw_supercell_carry_the_overlap_derivative_of_p_atoms_along_x() {
    derivative_functions_sweep("N2 chain", nitrogen_chain_cell(), [2, 1, 1], &[0, 1], &[0]);
}

/// [`derivative_functions_sweep`] on p functions, both atoms of the N2 chain, along the second
/// Cartesian axis.
#[test]
fn the_derivative_functions_of_a_paw_supercell_carry_the_overlap_derivative_of_p_atoms_along_y() {
    derivative_functions_sweep("N2 chain", nitrogen_chain_cell(), [2, 1, 1], &[0, 1], &[1]);
}

/// [`derivative_functions_sweep`] on p functions, both atoms of the N2 chain, along the third
/// Cartesian axis.
#[test]
fn the_derivative_functions_of_a_paw_supercell_carry_the_overlap_derivative_of_p_atoms_along_z() {
    derivative_functions_sweep("N2 chain", nitrogen_chain_cell(), [2, 1, 1], &[0, 1], &[2]);
}

/// The Coulomb (J) and exchange (K) parts of the closed-shell two-body energy of the raw-AO
/// density `P = 2 C C^T` (`C` the occupied orbitals, raw AOs) as Coulomb forms over `C`:
/// J `(1, 2 I)`, K `(-2, e_i e_i^T)` and `(-2, (e_i e_j^T + e_j e_i^T) / sqrt 2)`.
fn closed_shell_forms(r: usize) -> (Vec<(f64, DMatrix<f64>)>, Vec<(f64, DMatrix<f64>)>) {
    let coulomb = vec![(1., DMatrix::<f64>::identity(r, r) * 2.)];
    let mut exchange = Vec::new();
    for i in 0..r {
        for j in 0..=i {
            let mut x = DMatrix::<f64>::zeros(r, r);
            if i == j {
                x[(i, i)] = 1.;
            } else {
                x[(i, j)] = std::f64::consts::FRAC_1_SQRT_2;
                x[(j, i)] = std::f64::consts::FRAC_1_SQRT_2;
            }
            exchange.push((-2., x));
        }
    }
    (coulomb, exchange)
}

/// `(E_J, E_K)` of the raw-AO density `p` on the raw-AO integrals `eri` (chemists' order).
fn coulomb_exchange(eri: &[f64], p: &DMatrix<f64>) -> (f64, f64) {
    let m = p.nrows();
    let (mut j, mut k) = (0., 0.);
    for ab in 0..m * m {
        for cd in 0..m * m {
            let (a, b, c, d) = (ab / m, ab % m, cd / m, cd % m);
            j += 0.5 * eri[ab * m * m + cd] * p[(a, b)] * p[(c, d)];
            k -= 0.25 * eri[ab * m * m + cd] * p[(a, c)] * p[(b, d)];
        }
    }
    (j, k)
}

/// The RHF state of the supercell of `mesh` on `setup`: its Hamiltonian, the occupied orbitals
/// in raw AOs, the raw-AO density `P = 2 C C^T`, the raw-AO one-body operator and integrals.
#[allow(clippy::type_complexity)]
fn rhf_state(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    cholesky: Option<f64>,
) -> (
    mandacaru_molecular::MolecularIntegrals,
    DMatrix<f64>,
    DMatrix<f64>,
    DMatrix<f64>,
    Vec<f64>,
) {
    let copy = setup
        .with_positions(ctx, &setup.fractional().unwrap())
        .unwrap();
    let base = mandacaru_molecular::MolecularIntegrals::paw_supercell(
        ctx,
        std::sync::Arc::new(copy),
        mesh,
        cholesky,
    )
    .unwrap();
    let n = base.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let rhf = base.mean_field("rhf", [n / 2, n / 2], &options).unwrap();
    assert!(rhf.converged);
    let raw = &base.lowdin * rhf.coefficients[0].map(|v| v.re);
    let occupied: DMatrix<f64> = raw.columns(0, n / 2).into_owned();
    let p: DMatrix<f64> = &occupied * occupied.transpose() * 2.;
    let (_, h, eri) = raw_atomic_orbitals(&base);
    (base, occupied, p, h, eri)
}

/// The two-body forms on one supercell: at fixed raw-AO coefficients (the RHF occupied
/// orbitals), J and K apart, the forms' energies equal the supercell Hamiltonian's own two-body
/// energy (its Cholesky-factored integrals in raw AOs), and the derivative (the functions' and the
/// shapes' motion) equals the Richardson limit of central differences of the forms' energies under
/// a collective displacement (`steps`, Bohr) on `components`. Returns the worst miss, the energy
/// identity's gap and the J and K totals.
#[allow(clippy::type_complexity)]
fn two_body_sweep(
    ctx: &Context,
    name: &str,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    occupied: &DMatrix<f64>,
    p: &DMatrix<f64>,
    eri: Option<&[f64]>,
    components: &[(usize, usize)],
    steps: &[f64],
) -> (f64, f64, Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let r = occupied.ncols();
    let (coulomb, exchange) = closed_shell_forms(r);
    let all: Vec<(f64, DMatrix<f64>)> = coulomb.iter().chain(&exchange).cloned().collect();
    let split = |energies: Vec<f64>| (energies[0], energies[1..].iter().sum::<f64>());
    let (ej, ek) = eri.map_or((f64::NAN, f64::NAN), |eri| coulomb_exchange(eri, p));
    let (fj, fk) = split(two_body_energies(ctx, setup, mesh, occupied, &all).unwrap());
    let identity = if eri.is_some() {
        (ej - fj).abs().max((ek - fk).abs())
    } else {
        0.
    };
    println!("{name} {mesh:?}: {r} occupied; E_J {ej:.12} forms {fj:.12} gap {:.1e}; E_K {ek:.12} forms {fk:.12} gap {:.1e}", (ej - fj).abs(), (ek - fk).abs());
    let gj = two_body_gradient(ctx, setup, mesh, occupied, &coulomb).unwrap();
    let gk = two_body_gradient(ctx, setup, mesh, occupied, &exchange).unwrap();
    println!(
        "{name}: sampled Bloch sums gap {:.1e}, imaginary parts J {:.1e} K {:.1e}",
        gj.samples.max(gk.samples),
        gj.imaginary,
        gk.imaginary
    );
    let (tj, tk) = (gj.total(), gk.total());
    let mut worst = 0f64;
    for &(atom, axis) in components {
        let (mut dj, mut dk) = (Vec::new(), Vec::new());
        for &step in steps {
            let mut sides = Vec::new();
            for sign in [1., -1.] {
                let mut shift = [0.; 3];
                shift[axis] = sign * step;
                sides.push(split(
                    two_body_energies(ctx, &moved(ctx, setup, atom, shift), mesh, occupied, &all)
                        .unwrap(),
                ));
            }
            dj.push((sides[0].0 - sides[1].0) / (2. * step));
            dk.push((sides[0].1 - sides[1].1) / (2. * step));
        }
        let (oj, ok) = (richardson(&dj), richardson(&dk));
        let (mj, mk) = ((tj[atom][axis] - oj).abs(), (tk[atom][axis] - ok).abs());
        // The oracle's own resolution: the two ladders one level shorter (the largest and the
        // smallest steps dropped in turn) differ by about the deepest level's error.
        let spread = |d: &[f64]| (richardson(&d[..d.len() - 1]) - richardson(&d[1..])).abs();
        println!(
            "{name} atom {atom} axis {axis}: J analytic {:+.12} (functions {:+.12}, shapes {:+.12}) oracle {oj:+.12} miss {mj:.2e} spread {:.2e}; K analytic {:+.12} (functions {:+.12}, shapes {:+.12}) oracle {ok:+.12} miss {mk:.2e} spread {:.2e}",
            tj[atom][axis], gj.functions[atom][axis], gj.shapes[atom][axis], spread(&dj), tk[atom][axis], gk.functions[atom][axis], gk.shapes[atom][axis], spread(&dk)
        );
        worst = worst.max(mj).max(mk);
    }
    println!("{name}: worst two-body miss {worst:.2e} Ha/Bohr; forms' energy against the Hamiltonian's {identity:.1e} Ha");
    (worst, identity, tj, tk)
}

/// The two-body derivative on s functions: the two-body sweep of the H2 chain (2,1,1) on every atom
/// and axis against the central differences of the forms' energies.
#[test]
fn the_two_body_derivative_of_a_paw_supercell_equals_the_central_differences_of_its_forms() {
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    let mesh = [2, 1, 1];
    let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let (_, occupied, p, _, eri) = rhf_state(&ctx, &setup, mesh, Some(1e-12));
    let every: Vec<(usize, usize)> = (0..2).flat_map(|a| (0..3).map(move |x| (a, x))).collect();
    let (worst, identity, _, _) = two_body_sweep(
        &ctx,
        "H2 chain",
        &setup,
        mesh,
        &occupied,
        &p,
        Some(&eri),
        &every,
        &[4e-3, 2e-3, 1e-3],
    );
    assert!(identity < 1e-9, "{identity:e}");
    assert!(worst < 1e-9, "two-body: {worst:e}");
}

/// The one-body and two-body layers of the H2 chain (2,1,1) together against the fixed-density
/// oracle of the supercell Hamiltonian, and the relaxed RHF force (the overlap term of
/// `W = P F P / 2` subtracted) against the displaced SCF, on the `(atom, axis)` components
/// `checked`.
fn fixed_density_and_relaxed_forces(checked: &[(usize, usize)]) {
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    let mesh = [2, 1, 1];
    let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let (base, occupied, p, h, eri) = rhf_state(&ctx, &setup, mesh, Some(1e-12));
    let n = base.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let (coulomb, exchange) = closed_shell_forms(occupied.ncols());
    let tj = two_body_gradient(&ctx, &setup, mesh, &occupied, &coulomb)
        .unwrap()
        .total();
    let tk = two_body_gradient(&ctx, &setup, mesh, &occupied, &exchange)
        .unwrap()
        .total();
    // The one-body layer at (P, W = 0) and the two-body layer against the fixed-density
    // oracle of the supercell Hamiltonian (its Cholesky-factored integrals, Richardson of 8, 4,
    // 2, 1 mBohr), and the relaxed RHF force through the overlap term.
    let m = h.nrows();
    let fock = DMatrix::from_fn(m, m, |a, b| {
        h[(a, b)]
            + (0..m * m)
                .map(|cd| {
                    let (c, d) = (cd / m, cd % m);
                    p[(c, d)]
                        * (eri[(a * m + b) * m * m + cd]
                            - 0.5 * eri[(a * m + c) * m * m + b * m + d])
                })
                .sum::<f64>()
    });
    let w = &p * fock * &p * 0.5;
    let zero = DMatrix::<f64>::zeros(m, m);
    let one = one_body_gradient(&ctx, &setup, mesh, &p, &zero)
        .unwrap()
        .gradient();
    let overlap = one_body_gradient(&ctx, &setup, mesh, &zero, &w)
        .unwrap()
        .gradient();
    let ions = one_body_gradient(&ctx, &setup, mesh, &zero, &zero)
        .unwrap()
        .gradient();
    let mut fixed_worst = 0f64;
    let mut net = 0f64;
    for &(atom, axis) in checked {
        let (mut fixed, mut relaxed) = (Vec::new(), Vec::new());
        for &step in &[8e-3, 4e-3, 2e-3, 1e-3] {
            let mut sides = Vec::new();
            for sign in [1., -1.] {
                let mut shift = [0.; 3];
                shift[axis] = sign * step;
                let moved = displaced(&ctx, &setup, mesh, atom, shift);
                let (_, h, eri) = raw_atomic_orbitals(&moved);
                let state = moved.mean_field("rhf", [n / 2, n / 2], &options).unwrap();
                assert!(state.converged);
                sides.push((
                    closed_shell_energy(&h, &eri, moved.nuclear, &p),
                    state.electronic_energy + moved.nuclear,
                ));
            }
            fixed.push((sides[0].0 - sides[1].0) / (2. * step));
            relaxed.push((sides[0].1 - sides[1].1) / (2. * step));
        }
        let (fixed, relaxed) = (richardson(&fixed), richardson(&relaxed));
        let analytic = one[atom][axis] + tj[atom][axis] + tk[atom][axis];
        let force = analytic + (overlap[atom][axis] - ions[atom][axis]);
        let (miss, relaxed_miss) = ((analytic - fixed).abs(), (force - relaxed).abs());
        println!("atom {atom} axis {axis}: fixed density analytic {analytic:+.12} oracle {fixed:+.12} miss {miss:.2e}; relaxed RHF analytic {force:+.12} oracle {relaxed:+.12} miss {relaxed_miss:.2e} Ha/Bohr");
        fixed_worst = fixed_worst.max(miss);
        if axis == 0 {
            net += force;
        }
    }
    println!("worst fixed-density miss {fixed_worst:.2e} Ha/Bohr; analytic net RHF force along x {net:.2e}");
    assert!(fixed_worst < 1e-9, "fixed-density force: {fixed_worst:e}");
}

#[test]
fn the_two_body_derivative_of_a_paw_supercell_closes_against_the_fixed_density_oracle_along_the_chain_on_the_first_atom(
) {
    fixed_density_and_relaxed_forces(&[(0, 0)]);
}

#[test]
fn the_two_body_derivative_of_a_paw_supercell_closes_against_the_fixed_density_oracle_along_the_chain_on_the_second_atom(
) {
    fixed_density_and_relaxed_forces(&[(1, 0)]);
}

#[test]
fn the_two_body_derivative_of_a_paw_supercell_closes_against_the_fixed_density_oracle_across_the_chain(
) {
    fixed_density_and_relaxed_forces(&[(0, 1)]);
}

/// `sum gamma h + 1/2 sum Gamma <pq|rs> + E_nn` of the raw-AO orbitals `a` on `integrals`
/// (spin-summed RDMs over the columns of `a`).
fn energy_at_fixed_orbitals(
    integrals: &mandacaru_molecular::MolecularIntegrals,
    a: &DMatrix<f64>,
    one: &[f64],
    two: &[f64],
) -> f64 {
    use mandacaru_molecular::transform;
    let ctx = &integrals.context;
    let m = integrals.m();
    let t = a.ncols();
    let c = (integrals.lowdin.clone().try_inverse().unwrap() * a).map(|v| C64::new(v, 0.));
    let h = DMatrix::from_row_slice(m, m, integrals.one.as_slice()).map(|v| C64::new(v, 0.));
    let h = c.adjoint() * h * &c;
    let eri = integrals.eri().unwrap();
    let g = transform::four(ctx, &eri, [&c, &c, &c, &c]).unwrap();
    let mut energy = integrals.nuclear;
    for p in 0..t {
        for q in 0..t {
            energy += one[p * t + q] * h[(p, q)].re;
        }
    }
    for (d, v) in two.iter().zip(g.as_slice()) {
        energy += 0.5 * d * v.re;
    }
    energy
}

/// The fixed-density gradient through the seam (`MolecularIntegrals::fixed_density_gradient` of a PAW-LCAO supercell):
/// the ADAPT-VQE state of the H2 chain (2,1,1) (8 qubits, full space) at fixed raw-AO orbitals,
/// its spin-summed RDMs as `FixedDensities` (the Coulomb forms of `two_body_forms`), against the
/// central differences of the energy at fixed orbitals on the collectively displaced supercell
/// with fixed Cholesky pivots (Richardson of 4, 2, 1 mBohr). The seam returns each image's share
/// (`1/N` of its primitive atom's derivative), so the images summed are the collective derivative.
fn fixed_density_gradient_of_an_adapt_state(checked: std::ops::Range<usize>) {
    use mandacaru_math::{Geometry, LengthUnit};
    use mandacaru_molecular::{
        variational_gradient::two_body_forms, variational_gradient::FixedDensities,
    };
    use mandacaru_quantum::{properties, SolveOptions};
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    let mesh = [2, 1, 1];
    let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let base = displaced(&ctx, &setup, mesh, 0, [0.; 3]);
    let n = base.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let state = base.mean_field("rhf", [n / 2, n / 2], &options).unwrap();
    let model = state.model(&base).unwrap();
    let problem = model
        .problem(&ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let rdm = properties::spatial_rdms(
        &ctx,
        &problem.encoding,
        problem.register("test").unwrap(),
        solved.state.as_slice(),
    )
    .unwrap();
    let t = rdm.m;
    let one: Vec<f64> = rdm.one.as_slice().iter().map(|v| v.re).collect();
    let two: Vec<f64> = rdm.two.as_slice().iter().map(|v| v.re).collect();
    let a = &base.lowdin * state.model_orbitals.map(|v| v.re);
    assert_eq!(a.ncols(), t);
    let m = base.m();
    let densities = FixedDensities {
        one: &a * DMatrix::from_row_slice(t, t, &one) * a.transpose(),
        weighted: DMatrix::zeros(m, m),
        frame: a.clone(),
        two: two_body_forms(&two, t).unwrap(),
        cluster_frame: None,
    };
    let at_base = energy_at_fixed_orbitals(&base, &a, &one, &two);
    println!("ADAPT on the H2 chain (2,1,1): energy {:.12}, at fixed orbitals {at_base:.12} Ha; {} forms", solved.energy, densities.two.len());
    assert!((at_base - solved.energy).abs() < 1e-9);
    let gradient = base.fixed_density_gradient(&densities).unwrap();
    for (term, values) in &gradient.terms {
        println!(
            "term {term}: {:?}",
            values
                .as_slice()
                .iter()
                .map(|v| format!("{v:+.6e}"))
                .collect::<Vec<_>>()
        );
    }
    let atoms = setup.centers.len();
    let cells = 2;
    let mut worst = 0f64;
    for atom in checked {
        for axis in 0..3 {
            let analytic: f64 = (0..cells)
                .map(|cell| gradient.total.as_slice()[(cell * atoms + atom) * 3 + axis])
                .sum();
            let mut differences = Vec::new();
            for &step in &[4e-3, 2e-3, 1e-3] {
                let mut sides = Vec::new();
                for sign in [1., -1.] {
                    let mut positions = base.geometry.positions().to_vec();
                    for cell in 0..cells {
                        positions[cell * atoms + atom][axis] += sign * step;
                    }
                    let geometry = Geometry::new(
                        base.geometry.numbers().to_vec(),
                        positions,
                        *base.geometry.cell(),
                        base.geometry.pbc(),
                        LengthUnit::Bohr,
                    )
                    .unwrap();
                    let moved = base.at_geometry_with_fixed_pivots(geometry).unwrap();
                    sides.push(energy_at_fixed_orbitals(&moved, &a, &one, &two));
                }
                differences.push((sides[0] - sides[1]) / (2. * step));
            }
            let oracle = richardson(&differences);
            let miss = (analytic - oracle).abs();
            println!("atom {atom} axis {axis}: analytic {analytic:+.12} oracle {oracle:+.12} miss {miss:.2e} Ha/Bohr");
            worst = worst.max(miss);
        }
    }
    println!("worst miss {worst:.2e} Ha/Bohr");
    assert!(worst < 1e-8, "{worst:e}");
}

#[test]
fn the_fixed_density_gradient_of_an_adapt_state_on_a_paw_supercell_is_the_derivative_at_fixed_orbitals_of_the_first_atom(
) {
    fixed_density_gradient_of_an_adapt_state(0..1);
}

#[test]
fn the_fixed_density_gradient_of_an_adapt_state_on_a_paw_supercell_is_the_derivative_at_fixed_orbitals_of_the_second_atom(
) {
    fixed_density_gradient_of_an_adapt_state(1..2);
}

/// The per-cell force of the H2 chain (2,1,1) on the PAW-LCAO supercell: its context, setup and the
/// mesh, the SCF options (tolerance 1e-12) and the converged mean-field state of `integrals`
/// (`"rhf"`, or `"uhf"` for the triplet) with its gradient
/// (`MolecularIntegrals::gradient`, the derivative of the energy per cell).
struct ChainForces {
    ctx: Context,
    setup: PeriodicSetup,
    mesh: [usize; 3],
    options: ScfOptions,
}

impl ChainForces {
    fn new() -> Self {
        let ctx = Context::new(Some(4), 3 << 30).unwrap();
        let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
        Self {
            ctx,
            setup,
            mesh: [2, 1, 1],
            options: ScfOptions {
                tolerance: 1e-12,
                ..ScfOptions::default()
            },
        }
    }

    /// The chain with its primitive atom `atom` moved by `shift` (Bohr).
    fn displaced(&self, atom: usize, shift: [f64; 3]) -> mandacaru_molecular::MolecularIntegrals {
        displaced(&self.ctx, &self.setup, self.mesh, atom, shift)
    }

    /// The converged state of `method` (`"rhf"`: closed shell; `"uhf"`: the triplet).
    fn state(
        &self,
        integrals: &mandacaru_molecular::MolecularIntegrals,
        method: &str,
    ) -> mandacaru_molecular::MeanField {
        let n = integrals.neutral_electrons();
        let counts = if method == "uhf" {
            [n / 2 + 1, n / 2 - 1]
        } else {
            [n / 2, n / 2]
        };
        let state = integrals.mean_field(method, counts, &self.options).unwrap();
        assert!(state.converged);
        state
    }

    /// The per-cell gradient of the state of `method`, atom-major (`3 * atom + axis`).
    fn force(&self, integrals: &mandacaru_molecular::MolecularIntegrals, method: &str) -> Vec<f64> {
        integrals
            .gradient(&self.state(integrals, method))
            .unwrap()
            .total
            .as_slice()
            .to_vec()
    }

    /// The energy of the state of `method` on the chain displaced by `shift`: electrons and ions.
    fn energy(&self, atom: usize, shift: [f64; 3], method: &str) -> f64 {
        let moved = self.displaced(atom, shift);
        self.state(&moved, method).electronic_energy + moved.nuclear
    }

    /// The per-cell central difference of the energy of `method` along `axis` of `atom`, the
    /// Richardson limit of the ladder `steps` (Bohr): the oracle of the analytic gradient.
    fn oracle(&self, atom: usize, axis: usize, steps: &[f64], method: &str) -> f64 {
        let differences: Vec<f64> = steps
            .iter()
            .map(|&step| {
                let mut shift = [0.; 3];
                shift[axis] = step;
                let plus = self.energy(atom, shift, method);
                shift[axis] = -step;
                let minus = self.energy(atom, shift, method);
                (plus - minus) / (2. * step)
            })
            .collect();
        richardson(&differences) / 2.
    }
}

/// The per-cell RHF force of the H2 chain (2,1,1) on the PAW-LCAO supercell against Richardson
/// (8, 4, 2, 1 mBohr) of central differences of displaced RHF energies, the relaxed RHF oracle of
/// the closure test above taken live. Constants frozen from that test went stale twice: the
/// energy surface moved after the library of 2026-11-16 (a miss of 2.7e-8 Ha/Bohr, then re-frozen)
/// and again with the releases of 2026-11-17 and 2026-11-18 (cumulative misses of 5.0e-9 and
/// 4.17e-8 against the same constants), while the analytic gradient followed the surface to 1.4e-11
/// and the UHF test's live oracle to 5e-12 each time: a constant measures the date of its freeze,
/// not the gradient. The net force of the chain is reported against 1e-10 Ha/Bohr (the grid's egg
/// box sets its floor).
#[test]
fn the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy() {
    let chain = ChainForces::new();
    let base = chain.force(&chain.displaced(0, [0.; 3]), "rhf");
    let mut value = 0f64;
    for (atom, axis) in [(0, 0), (0, 1), (1, 0)] {
        let oracle = chain.oracle(atom, axis, &[8e-3, 4e-3, 2e-3, 1e-3], "rhf");
        let miss = (base[3 * atom + axis] - oracle).abs();
        println!("RHF value, atom {atom} axis {axis}: per-cell g {:+.12} oracle {oracle:+.12} miss {miss:.2e} Ha/Bohr", base[3 * atom + axis]);
        value = value.max(miss);
    }
    println!("RHF gradient value worst miss {value:.2e} Ha/Bohr");
    assert!(value < 1e-9, "{value:e}");
    let net: Vec<f64> = (0..3).map(|x| base[x] + base[3 + x]).collect();
    println!(
        "H2 chain (2,1,1) RHF: per-cell gradient {base:.10?} Ha/Bohr, net {net:.2?} against 1e-10"
    );
}

/// The UHF force: the triplet H2 chain (2,1,1) against central differences of displaced UHF
/// energies, at the RHF tolerance 1e-12: every displaced triplet converges from each of the three
/// starts in 23 iterations to residuals of 2e-15 to 1e-13 (measured 2026-11-15; an earlier state
/// of the integrals stalled one displaced triplet at 2.8e-12, and the branch ran at 1e-11).
#[test]
fn the_uhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy() {
    let chain = ChainForces::new();
    let g = chain.force(&chain.displaced(0, [0.; 3]), "uhf");
    let mut value = 0f64;
    for (atom, axis) in [(0, 0), (1, 1)] {
        let oracle = chain.oracle(atom, axis, &[4e-3, 2e-3, 1e-3], "uhf");
        let miss = (g[3 * atom + axis] - oracle).abs();
        println!("UHF triplet value, atom {atom} axis {axis}: per-cell g {:+.12} oracle {oracle:+.12} miss {miss:.2e} Ha/Bohr", g[3 * atom + axis]);
        value = value.max(miss);
    }
    println!("UHF gradient value worst miss {value:.2e} Ha/Bohr");
    assert!(value < 1e-9, "{value:e}");
}

/// The acoustic sum rule `sum_a dF_a/dtau_b` of the H2 chain (2,1,1), by central differences of
/// the analytic RHF forces under a collective displacement of `b` (2 mBohr; reported against 1e-8).
#[test]
fn the_acoustic_sum_of_the_forces_of_a_paw_supercell_is_reported() {
    let chain = ChainForces::new();
    let force = |atom: usize, shift: [f64; 3]| chain.force(&chain.displaced(atom, shift), "rhf");
    let step = 2e-3;
    let mut worst = 0f64;
    for atom in 0..2 {
        for axis in 0..2 {
            let mut shift = [0.; 3];
            shift[axis] = step;
            let plus = force(atom, shift);
            shift[axis] = -step;
            let minus = force(atom, shift);
            let rule: Vec<f64> = (0..3)
                .map(|x| (plus[x] + plus[3 + x] - minus[x] - minus[3 + x]) / (2. * step))
                .collect();
            let constant = (plus[3 * atom + axis] - minus[3 * atom + axis]) / (2. * step);
            println!("b = atom {atom} axis {axis}: sum_a dF_a/dtau_b {rule:.3?} (the force constant d g_b/d tau_b {constant:+.6e}) Ha/Bohr^2");
            worst = worst.max(rule.iter().fold(0f64, |a, v| a.max(v.abs())));
        }
    }
    println!("worst acoustic sum {worst:.2e} Ha/Bohr^2 against 1e-8");
}

/// The degenerate Fermi level refused by name: the half-filled H chain on a (4,1,1) mesh (its
/// `+-1/4` pair), and the same RHF state with its lowest empty level moved onto its highest
/// occupied one.
#[test]
fn a_degenerate_fermi_level_of_a_paw_supercell_has_no_force() {
    let ctx = &Context::new(Some(4), 3 << 30).unwrap();
    let options = &ScfOptions {
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let half_filled = paw_supercell_support::Primitive {
        lattice: nalgebra::Matrix3::new(2.8, 0.3, 0.2, 0., 7., 0.4, 0., 0., 7.),
        shape: [8, 20, 20],
        atoms: vec![("H", [0.1, 0.2, 0.15])],
    };
    let metal = displaced(
        ctx,
        &cells_of(ctx, "lda-sr", false, &half_filled, 1, [0.; 3]),
        [4, 1, 1],
        0,
        [0.; 3],
    );
    let mut rhf = metal.mean_field("rhf", [2, 2], options).unwrap();
    let gap = rhf.energies[0][2] - rhf.energies[0][1];
    let answer = metal.gradient(&rhf);
    println!(
        "H chain (4,1,1) RHF {:.10} (converged {}), levels {:.6?}, gap {gap:.3e} Ha: {}",
        rhf.electronic_energy,
        rhf.converged,
        &rhf.energies[0][..4],
        answer
            .as_ref()
            .map_or_else(|e| format!("refused: {e}"), |_| "a force".into())
    );
    if rhf.converged && gap < 1e-8 {
        assert!(matches!(answer, Err(mandacaru_math::Error::Unsupported(_))));
    }
    rhf.converged = true;
    rhf.energies[0][2] = rhf.energies[0][1];
    let error = metal
        .gradient(&rhf)
        .err()
        .expect("a degenerate Fermi level is refused");
    println!("degenerate Fermi level: {error}");
    assert!(
        matches!(error, mandacaru_math::Error::Unsupported(_))
            && error.to_string().contains("Fermi level"),
        "{error}"
    );
}
