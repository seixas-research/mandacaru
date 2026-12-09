//! The analytic force of a variational state on the PAW-LCAO supercell: sanity checks of every layer,
//! one finite-difference check of the whole.
//!
//! The one finite-difference check of this family (the owner's budget order of 2026-11-25 and
//! 2026-12-09: one per family, under about 5 s) is
//! `the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy`: one component of the relaxed
//! RHF force of the H2 chain against central differences of displaced RHF energies. Every layer of
//! that force is checked here without a displaced supercell: the one-body convention against the
//! mesh crystal's own operators, the compensation-charge block against the metric block, the
//! translational sum rule of each layer, the energy identity of the two-body forms, the layers
//! composed against the engine's own gradient, the imaginary parts and the sampled Bloch sums.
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
    cells_of, displaced, hydrogen_chain_cell, lithium_hydride_cell, nitrogen_chain_cell,
    raw_atomic_orbitals,
};

/// A symmetric supercell matrix that is not positive (a relaxed density need not be).
fn symmetric(size: usize, seed: f64, diagonal: f64) -> DMatrix<f64> {
    DMatrix::from_fn(size, size, |a, b| {
        let (i, j) = (a.min(b) as f64, a.max(b) as f64);
        0.3 * (seed * (7. * i + 3. * j + 1.)).sin() + if a == b { diagonal } else { 0. }
    })
}

/// The largest absolute value over the primitive atoms' sum of `values[atom][axis]` along each axis:
/// a collective translation of every atom is a rigid motion of the crystal, so the layers' forces
/// sum to zero up to the grid's egg box.
fn net(values: &[[f64; 3]]) -> f64 {
    (0..3)
        .map(|axis| values.iter().map(|v| v[axis]).sum::<f64>().abs())
        .fold(0., f64::max)
}

/// The one-body layer of the PAW-LCAO supercell at a fixed raw-AO density `P` and energy-weighted
/// density `W` (both symmetric, not positive) is the crystal's force engines at the mesh points
/// (`one_body_gradient`), on s and p functions (the N2 chain: the complex harmonics `U` count). The
/// convention first: `sum_k (1/N) Re tr[D(k) h(k)]` with the mesh crystal's own bare operator and
/// one-center operator equals `tr(P h)` of the folded supercell, and the same for `S`, on a
/// (3,1,1) mesh (points off the time-reversal-invariant ones, so the phase and the side of `U`
/// count). Then the sum rule of each term group: the ions' derivative, the derivative of `tr(P h)`
/// plus the ions and the derivative of `tr(W S)` each sum to zero over the primitive atoms (a
/// collective translation is a rigid motion), and the ions' pass is the one at zero densities.
fn one_body_layers(
    cases: Vec<(&str, paw_supercell_support::Primitive, [usize; 3])>,
    sum_rule: f64,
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
        let ions = one_body_gradient(&ctx, &setup, mesh, &zero, &zero)
            .unwrap()
            .gradient();
        let (dh, ds) = (one_body.gradient(), weighted.gradient());
        let overlap_term: Vec<[f64; 3]> = ds
            .iter()
            .zip(&ions)
            .map(|(s, i)| [s[0] - i[0], s[1] - i[1], s[2] - i[2]])
            .collect();
        let (net_ions, net_h, net_s) = (net(&ions), net(&dh), net(&overlap_term));
        let largest =
            |values: &[[f64; 3]]| values.iter().flatten().fold(0f64, |a, v| a.max(v.abs()));
        println!(
            "{name}: largest |d tr(P h)| {:.3e}, |d tr(W S)| {:.3e}, |d E_ions| {:.3e}; net over the atoms: tr(P h) {net_h:.2e}, tr(W S) {net_s:.2e}, ions {net_ions:.2e} Ha/Bohr",
            largest(&dh), largest(&overlap_term), largest(&ions)
        );
        for (term, values) in one_body.terms() {
            let largest = values.iter().flatten().fold(0f64, |a, v| a.max(v.abs()));
            if largest > 0. {
                println!("{name} term {term}: largest {largest:.3e}");
            }
        }
        assert!(
            largest(&dh).is_finite() && largest(&dh) > 1e-3 && largest(&overlap_term) > 1e-3,
            "{name}: the derivative of a layer is zero or not finite"
        );
        assert!(net_ions < 1e-9, "{name}: ions net {net_ions:e}");
        assert!(net_h < sum_rule, "{name}: tr(P h) net {net_h:e}");
        assert!(net_s < sum_rule, "{name}: tr(W S) net {net_s:e}");
    }
}

/// The convention and the sum rules of the one-body layer on the H2 chain (3,1,1). The family's one
/// finite-difference check is `the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy`.
#[test]
fn the_one_body_derivative_of_a_paw_supercell_is_the_crystal_engines_at_the_mesh() {
    one_body_layers(vec![("H2 chain", hydrogen_chain_cell(), [3, 1, 1])], 1e-5);
}

/// The convention and the sum rules on LiH (2,1,1): two unlike atoms per cell.
#[test]
fn the_one_body_convention_of_a_paw_supercell_holds_for_lithium_hydride() {
    one_body_layers(vec![("LiH", lithium_hydride_cell(), [2, 1, 1])], 1e-5);
}

/// The convention and the sum rules on the N2 chain (3,1,1): p functions, the complex harmonics `U`
/// count.
#[test]
fn the_one_body_convention_of_a_paw_supercell_holds_for_a_nitrogen_chain() {
    // The egg box of the p functions on this grid: measured net 1.3e-4 Ha/Bohr for tr(P h).
    one_body_layers(vec![("N2 chain", nitrogen_chain_cell(), [3, 1, 1])], 1e-3);
}

/// The derivative functions of the PAW-LCAO supercell (the Bloch slopes of the moving atom's
/// functions, the projections' `P_X G_C - G_C Q_X`) as extra modes of the pair engine carry the
/// overlap's own derivative `M[d a, b] + M[a, d b]` of the pair densities' metric. Without a
/// displaced supercell: the metric block and the `G = 0` charge block (the compensation charges'
/// monopoles through `B_c`) are two routes to the same matrix and agree element by element, the
/// metric block is real, the derivatives of the atoms sum to zero for each axis (a collective
/// translation leaves the overlap unchanged), and the sampled Bloch sums are the crystal's. The
/// family's one finite-difference check is
/// `the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy`.
fn derivative_functions_sweep(
    name: &str,
    cell: paw_supercell_support::Primitive,
    mesh: [usize; 3],
) {
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    let setup = cells_of(&ctx, "lda-sr", false, &cell, 1, [0.; 3]);
    let base = PawSupercell::new(&ctx, &setup, mesh).unwrap();
    let size = base.overlap.nrows();
    let frame = DMatrix::<f64>::identity(size, size);
    let atoms = setup.centers.len();
    let (mut samples, mut largest, mut route, mut imaginary) = (0f64, 0f64, 0f64, 0f64);
    let mut sums = vec![DMatrix::<f64>::zeros(size, size); 3];
    for atom in 0..atoms {
        let (metric, charge, gap) = metric_gradient(&ctx, &setup, mesh, &frame, atom).unwrap();
        samples = samples.max(gap);
        for axis in 0..3 {
            for a in 0..size {
                for b in 0..size {
                    let value = metric[axis][(a, b)];
                    largest = largest.max(value.re.abs());
                    route = route.max((value.re - charge[axis][(a, b)].re).abs());
                    imaginary = imaginary.max(value.im.abs());
                    sums[axis][(a, b)] += value.re;
                }
            }
        }
    }
    let translation = sums.iter().fold(0f64, |a, s| a.max(s.amax()));
    println!(
        "{name} {mesh:?}: |dS| largest {largest:.3e}, metric against charge block {route:.2e}, imaginary {imaginary:.1e}, sum over the atoms {translation:.2e}, sampled Bloch sums gap {samples:.1e}"
    );
    assert!(
        largest.is_finite() && largest > 1e-3,
        "{name}: the overlap derivative is zero or not finite"
    );
    assert!(
        samples < 1e-12,
        "{name}: the sampled Bloch sums are not the crystal's: {samples:e}"
    );
    assert!(imaginary < 1e-9, "{name}: imaginary {imaginary:e}");
    assert!(
        route < 1e-9,
        "{name}: the metric and charge blocks differ by {route:e}"
    );
    // The grid's egg box: measured 1.7e-6 (H2 chain) and 7.6e-6 (N2 chain) against |dS| of 0.3.
    assert!(
        translation < 1e-4,
        "{name}: translation sum {translation:e}"
    );
}

/// [`derivative_functions_sweep`] on s functions, both atoms of the H2 chain on a (3,1,1) mesh.
#[test]
fn the_derivative_functions_of_a_paw_supercell_carry_the_overlap_derivative_of_s_atoms() {
    derivative_functions_sweep("H2 chain", hydrogen_chain_cell(), [3, 1, 1]);
}

/// [`derivative_functions_sweep`] on p functions (complex harmonics), both atoms of the N2 chain on
/// a (2,1,1) mesh, along every Cartesian axis.
#[test]
fn the_derivative_functions_of_a_paw_supercell_carry_the_overlap_derivative_of_p_atoms() {
    derivative_functions_sweep("N2 chain", nitrogen_chain_cell(), [2, 1, 1]);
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

/// The RHF state of the supercell of `mesh` on `setup`: its Hamiltonian, the converged mean-field
/// state, the occupied orbitals in raw AOs, the raw-AO density `P = 2 C C^T`, the raw-AO one-body
/// operator and integrals.
#[allow(clippy::type_complexity)]
fn rhf_state(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    cholesky: Option<f64>,
) -> (
    mandacaru_molecular::MolecularIntegrals,
    mandacaru_molecular::MeanField,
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
    (base, rhf, occupied, p, h, eri)
}

/// The layers of the RHF force of the H2 chain (2,1,1) on one converged state, without a displaced
/// supercell. The forms' energies (J and K apart) equal the supercell Hamiltonian's own two-body
/// energy (its Cholesky-factored integrals in raw AOs); the two-body derivative (the functions' and
/// the shapes' motion) has no imaginary part, its sampled Bloch sums are the crystal's and its
/// atoms sum to zero; the one-body layer at `P`, the two-body layer at the occupied orbitals and the
/// overlap term of the energy-weighted density `W = P F P / 2` (the ions' pass subtracted) compose
/// the relaxed collective force, which is the engine's per-cell gradient times the number of cells
/// (`MolecularIntegrals::gradient`), and sums to zero over the atoms. The family's one
/// finite-difference check is `the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy`.
#[test]
fn the_layers_of_the_rhf_force_of_a_paw_supercell_compose_the_engines_force() {
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    let mesh = [2, 1, 1];
    let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let (base, state, occupied, p, h, eri) = rhf_state(&ctx, &setup, mesh, Some(1e-12));
    let cells = mesh.iter().product::<usize>() as f64;
    let (coulomb, exchange) = closed_shell_forms(occupied.ncols());
    let all: Vec<(f64, DMatrix<f64>)> = coulomb.iter().chain(&exchange).cloned().collect();
    let (ej, ek) = coulomb_exchange(&eri, &p);
    let energies = two_body_energies(&ctx, &setup, mesh, &occupied, &all).unwrap();
    let (fj, fk) = (energies[0], energies[1..].iter().sum::<f64>());
    let identity = (ej - fj).abs().max((ek - fk).abs());
    println!("H2 chain {mesh:?}: {} occupied; E_J {ej:.12} forms {fj:.12}; E_K {ek:.12} forms {fk:.12}; gap {identity:.1e}", occupied.ncols());
    assert!(
        identity < 1e-9,
        "forms' energy against the Hamiltonian's: {identity:e}"
    );
    let gj = two_body_gradient(&ctx, &setup, mesh, &occupied, &coulomb).unwrap();
    let gk = two_body_gradient(&ctx, &setup, mesh, &occupied, &exchange).unwrap();
    println!(
        "sampled Bloch sums gap {:.1e}, imaginary parts J {:.1e} K {:.1e}",
        gj.samples.max(gk.samples),
        gj.imaginary,
        gk.imaginary
    );
    assert!(gj.samples.max(gk.samples) < 1e-12);
    assert!(gj.imaginary.max(gk.imaginary) < 1e-9);
    let (tj, tk) = (gj.total(), gk.total());
    let two_body: Vec<[f64; 3]> = tj
        .iter()
        .zip(&tk)
        .map(|(j, k)| [j[0] + k[0], j[1] + k[1], j[2] + k[2]])
        .collect();
    println!("two-body net over the atoms {:.2e} Ha/Bohr", net(&two_body));
    assert!(net(&two_body) < 1e-5, "two-body net {:e}", net(&two_body));
    // The relaxed collective force from the layers.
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
    let engine = base.gradient(&state).unwrap().total;
    let engine = engine.as_slice();
    let mut worst = 0f64;
    let mut force = Vec::new();
    for atom in 0..setup.centers.len() {
        let mut collective = [0f64; 3];
        for axis in 0..3 {
            collective[axis] = one[atom][axis]
                + tj[atom][axis]
                + tk[atom][axis]
                + (overlap[atom][axis] - ions[atom][axis]);
            let miss = (collective[axis] - cells * engine[3 * atom + axis]).abs();
            println!(
                "atom {atom} axis {axis}: layers {:+.12} engine {:+.12} miss {miss:.2e} Ha/Bohr",
                collective[axis],
                cells * engine[3 * atom + axis]
            );
            worst = worst.max(miss);
        }
        force.push(collective);
    }
    println!(
        "worst miss {worst:.2e}, net force of the layers {:.2e} Ha/Bohr",
        net(&force)
    );
    assert!(worst < 1e-8, "the layers against the engine: {worst:e}");
    assert!(net(&force) < 1e-5, "net force {:e}", net(&force));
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

/// The fixed-density gradient through the seam (`MolecularIntegrals::fixed_density_gradient` of a
/// PAW-LCAO supercell): the ADAPT-VQE state of the H2 chain (2,1,1) (8 qubits, full space) at fixed
/// raw-AO orbitals, its spin-summed RDMs as `FixedDensities` (the Coulomb forms of
/// `two_body_forms`). The energy at fixed orbitals equals the solver's energy; the seam returns each
/// image's share (`1/N` of its primitive atom's derivative), so the images and atoms summed are the
/// collective translation of the whole chain, which leaves the energy unchanged (net zero up to the
/// grid's egg box), and the derivative is finite and not zero. The family's one finite-difference
/// check is `the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy`.
#[test]
fn the_fixed_density_gradient_of_an_adapt_state_on_a_paw_supercell_has_no_net_force() {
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
    let total = gradient.total.as_slice();
    let largest = total.iter().fold(0f64, |a, v| a.max(v.abs()));
    let sums: Vec<f64> = (0..3)
        .map(|axis| total.iter().skip(axis).step_by(3).sum::<f64>())
        .collect();
    println!("largest component {largest:.3e}, net per axis {sums:?} Ha/Bohr");
    assert!(
        largest.is_finite() && largest > 1e-3,
        "the fixed-density gradient is zero or not finite"
    );
    assert!(
        sums.iter().all(|s| s.abs() < 1e-5),
        "net force of the fixed-density gradient {sums:?}"
    );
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

/// The per-cell RHF force of the H2 chain (2,1,1) on the PAW-LCAO supercell against Richardson
/// (4 and 2 mBohr) of central differences of displaced RHF energies on one component (atom 0 along
/// the chain): **the one finite-difference check of the PAW supercell force family** (the layers
/// are the sanity checks above, the triplet and the displaced chain follow below). Constants
/// frozen from this test went stale (the energy surface moves with every release of the grid
/// and the integrals, while the analytic gradient follows it to 1e-11): a live oracle measures
/// the gradient, a constant measures the date of its freeze. The net force of the chain is
/// bounded by the grid's egg box.
#[test]
fn the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy() {
    let chain = ChainForces::new();
    let base = chain.force(&chain.displaced(0, [0.; 3]), "rhf");
    let oracle = chain.oracle(0, 0, &[4e-3, 2e-3], "rhf");
    let miss = (base[0] - oracle).abs();
    println!(
        "RHF value, atom 0 axis 0: per-cell g {:+.12} oracle {oracle:+.12} miss {miss:.2e} Ha/Bohr",
        base[0]
    );
    assert!(miss < 1e-7, "{miss:e}");
    let net: Vec<f64> = (0..3).map(|x| base[x] + base[3 + x]).collect();
    println!(
        "H2 chain (2,1,1) RHF: per-cell gradient {base:.10?} Ha/Bohr, net {net:.2?} against 1e-5"
    );
    assert!(net.iter().all(|v| v.abs() < 1e-5), "net force {net:?}");
}

/// The UHF force of the triplet H2 chain (2,1,1) at the RHF tolerance 1e-12 (every displaced
/// triplet converges in 23 iterations to residuals of 2e-15 to 1e-13): a sanity check, finite, not
/// zero along the chain and summing to zero over the atoms. The family's one finite-difference
/// check is `the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy`.
#[test]
fn the_uhf_force_of_a_paw_supercell_is_finite_and_has_no_net_force() {
    let chain = ChainForces::new();
    let g = chain.force(&chain.displaced(0, [0.; 3]), "uhf");
    let net: Vec<f64> = (0..3).map(|x| g[x] + g[3 + x]).collect();
    println!("UHF triplet per-cell gradient {g:.10?} Ha/Bohr, net {net:.2?}");
    assert!(g.iter().all(|v| v.is_finite()));
    assert!(g.iter().fold(0f64, |a, v| a.max(v.abs())) > 1e-3);
    assert!(net.iter().all(|v| v.abs() < 1e-5), "net force {net:?}");
}

/// The acoustic sum rule of the analytic RHF forces of the H2 chain (2,1,1) at a displaced geometry
/// (the second atom moved by 0.2 Bohr along the chain and 0.1 across it): a rigid translation leaves
/// the energy unchanged, so the forces on the atoms sum to zero up to the grid's egg box (1e-5
/// Ha/Bohr). The family's one finite-difference check is
/// `the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy`.
#[test]
fn the_acoustic_sum_of_the_forces_of_a_paw_supercell_holds_at_a_displaced_geometry() {
    let chain = ChainForces::new();
    let g = chain.force(&chain.displaced(1, [0.2, 0.1, 0.]), "rhf");
    let net: Vec<f64> = (0..3).map(|x| g[x] + g[3 + x]).collect();
    println!("displaced chain: per-cell gradient {g:.10?}, sum over the atoms {net:?} Ha/Bohr");
    assert!(g.iter().fold(0f64, |a, v| a.max(v.abs())) > 1e-3);
    assert!(net.iter().all(|v| v.abs() < 1e-5), "net force {net:?}");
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
