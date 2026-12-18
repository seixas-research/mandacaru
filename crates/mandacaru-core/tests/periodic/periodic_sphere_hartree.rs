//! The one-center terms of the PAW spheres (`mandacaru_periodic::sphere_hartree`): the Hartree
//! `(1/2) dX . Delta W . dX` and the exchange-correlation remainder, both of which the datasets'
//! linearization leaves out. Needs `MANDACARU_PAW_PATH`.
use crate::setup_support::paw_root;

use mandacaru_math::{storage::MatrixSource, Context};
use mandacaru_paw::{
    atom_terms::{build, view},
    data::Species,
    digest::dataset_content_sha256,
    onecenter_xc::real_from_complex,
    pair_tables::layout,
    record::PawDataset,
};
use mandacaru_periodic::{
    setup::parse::{create_setup, AtomSpec, SetupInput},
    wannier::sampling,
    Crystal, Options, PeriodicResult,
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex64;
use std::sync::Arc;

const EV: f64 = 27.211_386_245_988;
const BOHR: f64 = 0.529_177_210_903;

struct Case {
    ctx: Context,
    record: Arc<PawDataset>,
    crystal: Crystal,
    result: PeriodicResult,
}

/// fcc Cu on the shipped `pbe-sr` record: `mesh` points per direction (Gamma centered), the
/// space-group wedge when `reduced`.
fn copper(reduced: bool) -> Case {
    solved(reduced, false, 200)
}

/// [`copper`] with the spin channels (a ferromagnetic start) when `spin`, after `iterations`
/// iterations (converged when the run is allowed enough of them). A mesh reduced by operations
/// follows the whole mesh iteration by iteration. The exact sphere terms enter once the density
/// residual is under 1e-2, so a run that compares their reports is long enough to pass it.
fn solved(reduced: bool, spin: bool, iterations: usize) -> Case {
    let (ctx, record, crystal) = built(reduced, spin);
    let options = Options {
        max_iterations: iterations,
        tolerance: 1e-9,
        density_tolerance: 1e-7,
        width: 0.2 / EV,
        ..Options::default()
    };
    let result = crystal.solve(&options).unwrap();
    assert!(result.converged || iterations < 100);
    Case {
        ctx,
        record,
        crystal,
        result,
    }
}

/// The crystal of [`copper`] before its SCF.
fn built(reduced: bool, spin: bool) -> (Context, Arc<PawDataset>, Crystal) {
    let ctx = Context::new(Some(2), 2usize << 30).unwrap();
    let path = paw_root().join("pbe-sr").join("Cu.parquet");
    let record = Arc::new(PawDataset::read(&ctx, &path).unwrap());
    let digest = dataset_content_sha256(&ctx, &path).unwrap();
    let x = 3.62 / BOHR;
    let lattice = Matrix3::from_columns(&[
        Vector3::new(0., x / 2., x / 2.),
        Vector3::new(x / 2., 0., x / 2.),
        Vector3::new(x / 2., x / 2., 0.),
    ]);
    let mesh = 3usize;
    let count = mesh * mesh * mesh;
    let input = SetupInput {
        mesh: reduced.then_some(([mesh; 3], true)),
        recipes: None,
        projector_basis: "raw".into(),
        lattice,
        grid_shape: [16, 16, 16],
        atoms: vec![AtomSpec {
            species: 0,
            symbol: "Cu".into(),
            fractional: [0.; 3],
            moment: if spin { 0.4 } else { 0. },
        }],
        kpoints_frac: if reduced {
            vec![]
        } else {
            (0..count)
                .map(|k| sampling::mesh_point([mesh; 3], k).unwrap())
                .collect()
        },
        weights: if reduced {
            vec![]
        } else {
            vec![1. / count as f64; count]
        },
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin,
        symmetry: reduced,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(vec![(path.to_string_lossy().into_owned(), digest)]),
        hubbard_u: None,
        charge: None,
    };
    let setup = create_setup(&ctx, input, vec![record.clone()]).unwrap();
    let crystal = setup.build(&ctx).unwrap();
    (ctx, record, crystal)
}

/// `(1/2) sum_k w_k (Tr[F_k dD])^2` of the atom's real-harmonic density matrix, from the species'
/// own eigen-decomposed pair tensor ([`mandacaru_paw::atom_terms::build`]): the reference route
/// that shares nothing with the crystal's complex-harmonic tensor.
fn real_route_energy(case: &Case) -> f64 {
    let c = &case.crystal;
    let (nk, p) = (c.points.len(), c.p);
    let mut projected = DMatrix::<Complex64>::zeros(p, p);
    for (k, point) in c.points.iter().enumerate() {
        for s in 0..c.spins {
            let m = case.result.matrices[s * nk + k].matrix(&case.ctx).unwrap();
            projected += point.projections.adjoint()
                * &*m
                * &point.projections
                * Complex64::new(point.weight, 0.);
        }
    }
    real_energy(&case.ctx, &case.record, c, &projected)
}

/// The sphere energy of the projected matrix `projected` by the real-harmonic route.
fn real_energy(
    ctx: &Context,
    record: &PawDataset,
    c: &Crystal,
    projected: &DMatrix<Complex64>,
) -> f64 {
    let species = Species::from_dataset(ctx, record, true, false).unwrap();
    let terms = build(ctx, &species).unwrap();
    let delta = real_density(&species, c, projected) - real_reference(&species);
    0.5 * terms
        .factors
        .iter()
        .zip(&terms.weights)
        .map(|(f, w)| {
            let t: f64 = f.iter().zip(delta.iter()).map(|(a, b)| a * b).sum();
            w * t * t
        })
        .sum::<f64>()
}

/// `D_real = U rho^T U^dagger` of the crystal's projected matrix `rho = P` in the real-harmonic
/// layout of `species` (raw projectors). The energy of a sphere is the same for `P` and its
/// transpose (the transpose is the reflection of the density through a plane, an isometry of the
/// spherical coupling), and a cubic site cannot tell the operators apart: the orientation of the
/// operator is not pinned by this test.
fn real_density(species: &Species, c: &Crystal, projected: &DMatrix<Complex64>) -> DMatrix<f64> {
    let local = layout(&view(species));
    let description = c.description.as_ref().unwrap();
    let column = |l: usize, m: i32, radial: usize| -> usize {
        description
            .projectors
            .iter()
            .position(|q| q.0 == 0 && q.1 == l && q.2 == m && q.3 == radial)
            .unwrap()
    };
    let unitary: Vec<DMatrix<Complex64>> = (0..4).map(|l| real_from_complex(l).unwrap()).collect();
    let n = local.len();
    let mut d = DMatrix::<f64>::zeros(n, n);
    for (x, a) in local.iter().enumerate() {
        for (y, b) in local.iter().enumerate() {
            let mut sum = Complex64::default();
            for m1 in -(a.l as i32)..=a.l as i32 {
                for m2 in -(b.l as i32)..=b.l as i32 {
                    let rho_t = projected[(column(b.l, m2, b.radial), column(a.l, m1, a.radial))];
                    sum += unitary[a.l][((a.m + a.l as i32) as usize, (m1 + a.l as i32) as usize)]
                        * rho_t
                        * unitary[b.l][((b.m + b.l as i32) as usize, (m2 + b.l as i32) as usize)]
                            .conj();
                }
            }
            d[(x, y)] = sum.re;
        }
    }
    d
}

/// The reference occupation `D0` in the real-harmonic layout of `species`.
fn real_reference(species: &Species) -> DMatrix<f64> {
    let local = layout(&view(species));
    let n = local.len();
    let mut d0 = DMatrix::<f64>::zeros(n, n);
    for (x, a) in local.iter().enumerate() {
        for (y, b) in local.iter().enumerate() {
            if a.channel == b.channel && a.m == b.m {
                d0[(x, y)] = species.channels[a.channel].reference[(a.radial, b.radial)];
            }
        }
    }
    d0
}

/// The crystal's complex-harmonic tensor and the species' real-harmonic eigen-decomposition give
/// the same sphere energy for the converged density matrix, and it is the energy the SCF added.
#[test]
fn complex_and_real_harmonic_routes_agree() {
    let case = copper(false);
    let report = case
        .result
        .sphere
        .as_ref()
        .expect("a crystal with its setup block has the sphere term");
    let real = real_route_energy(&case);
    assert!(
        report.hartree > 0.,
        "the remainder of a compressed sphere is positive"
    );
    assert!(
        (report.hartree - real).abs() < 1e-6 * report.hartree.abs().max(1e-3),
        "complex route {} Ha, real route {real} Ha",
        report.hartree
    );
}

/// The crystal's exchange-correlation remainder is the exact evaluator's at the converged density
/// matrix: the matrix in the dual real-harmonic layout is `V^{-1T} D_raw V^{-1}` of the raw one the
/// Hartree route above builds, the evaluator is built on the dual species directly, and the
/// remainder is `E_xc(D) - E_xc(D0) - Tr[v (D - D0)]` of its own tables.
#[test]
fn the_crystal_xc_remainder_is_the_evaluator_at_its_density() {
    let case = copper(false);
    let report = case.result.sphere.as_ref().unwrap();
    let raw = Species::from_dataset(&case.ctx, &case.record, true, false).unwrap();
    let dual = Species::from_dataset(&case.ctx, &case.record, false, true).unwrap();
    let projected = {
        let c = &case.crystal;
        let (nk, p) = (c.points.len(), c.p);
        let mut sum = DMatrix::<Complex64>::zeros(p, p);
        for (k, point) in c.points.iter().enumerate() {
            for s in 0..c.spins {
                let m = case.result.matrices[s * nk + k].matrix(&case.ctx).unwrap();
                sum += point.projections.adjoint()
                    * &*m
                    * &point.projections
                    * Complex64::new(point.weight, 0.);
            }
        }
        sum
    };
    let d_raw = real_density(&raw, &case.crystal, &projected);
    let local = layout(&view(&dual));
    // `D_dual = T D_raw T^T` with `T[x, a] = V^{-1}[radial_a, radial_x]` between channels of one `l`.
    let n = local.len();
    let mut t = DMatrix::<f64>::zeros(n, n);
    for (x, q) in local.iter().enumerate() {
        for (a, p) in local.iter().enumerate() {
            if p.channel == q.channel && p.m == q.m {
                let v = &case.record.channels[&(q.l as u32)].vanderbilt;
                let refs = (v.data().len() as f64).sqrt().round() as usize;
                let inverse = DMatrix::from_row_slice(refs, refs, v.data())
                    .try_inverse()
                    .unwrap();
                t[(x, a)] = inverse[(p.radial, q.radial)];
            }
        }
    }
    let d = &t * d_raw * t.transpose();
    let d0 = real_reference(&dual);
    let sphere = mandacaru_paw::onecenter_xc::SphereXc::<f64>::new(
        &dual,
        "pbe",
        mandacaru_paw::onecenter_xc::SPHERE_DEGREE,
    )
    .unwrap();
    let at = |d: &DMatrix<f64>| sphere.evaluate(&case.ctx, std::slice::from_ref(d)).unwrap();
    // The first-order part is the evaluator's own potential at the reference.
    let at0 = at(&d0);
    let linear: f64 = at0.potentials[0]
        .iter()
        .zip((&d - &d0).iter())
        .map(|(a, b)| a * b)
        .sum();
    let remainder = at(&d).energy - at0.energy - linear;
    assert!(
        (report.xc - remainder).abs() < 1e-6 * remainder.abs().max(1e-4),
        "crystal {} Ha, evaluator {remainder} Ha",
        report.xc
    );
}

/// The space-group wedge completes the density matrix of the sphere as it completes the moments:
/// the reduced mesh gives the energy of the whole mesh.
#[test]
fn reduced_mesh_completes_the_sphere_matrix() {
    let whole = solved(false, false, 30);
    let wedge = solved(true, false, 30);
    assert!(wedge.crystal.points.len() < whole.crystal.points.len());
    assert!(
        (whole.result.energy - wedge.result.energy).abs() < 1e-6,
        "whole {} Ha, wedge {} Ha",
        whole.result.energy,
        wedge.result.energy
    );
    for (what, a, b) in [
        (
            "Hartree",
            whole.result.sphere.as_ref().unwrap().hartree,
            wedge.result.sphere.as_ref().unwrap().hartree,
        ),
        (
            "xc",
            whole.result.sphere.as_ref().unwrap().xc,
            wedge.result.sphere.as_ref().unwrap().xc,
        ),
    ] {
        assert!(
            (a - b).abs() < 1e-6,
            "sphere {what} energy: whole {a} Ha, wedge {b} Ha"
        );
    }
}

/// A deterministic pseudo-random number in `[-1, 1)`.
fn noise(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
}

/// A random Hermitian block `n x n` (nonzero imaginary parts), scaled by `scale`.
fn hermitian(n: usize, scale: f64, state: &mut u64) -> Vec<Complex64> {
    let mut block = vec![Complex64::default(); n * n];
    for i in 0..n {
        for j in i..n {
            let value = if i == j {
                Complex64::new(noise(state), 0.)
            } else {
                Complex64::new(noise(state), noise(state))
            } * scale;
            block[i * n + j] = value;
            block[j * n + i] = value.conj();
        }
    }
    block
}

/// A random positive semidefinite block `n x n` (`scale / n` times `A A^dagger`, `A` complex): added to
/// a reference occupation it keeps the density of the sphere non-negative, which the
/// exchange-correlation of a sphere needs for its energy to be differentiable.
fn positive(n: usize, scale: f64, state: &mut u64) -> Vec<Complex64> {
    let a = DMatrix::<Complex64>::from_fn(n, n, |_, _| Complex64::new(noise(state), noise(state)));
    let k = &a * a.adjoint() * Complex64::new(scale / n as f64, 0.);
    k.transpose().iter().copied().collect()
}

/// Without any SCF: for a random Hermitian density matrix of the sphere (complex entries) the
/// operator is the derivative of the energy, `dE = sum_ij O[i, j] dP[j, i]` (so that the seam
/// `C O C^dagger` of `P = C^dagger M C` applies exactly it), and the complex-harmonic energy
/// equals the real-harmonic route's.
#[test]
fn the_operator_is_the_derivative_of_the_energy_for_a_complex_density_matrix() {
    let (ctx, record, crystal) = built(false, false);
    let sphere = crystal.sphere_hartree().unwrap().unwrap();
    assert!(sphere.exact_xc(), "PBE has the exact sphere xc");
    let p = crystal.p;
    let mut seed = 7u64;
    let reference = sphere.reference_blocks();
    let state: Vec<Vec<Complex64>> = reference
        .iter()
        .enumerate()
        .map(|(atom, block)| {
            let n = sphere.columns(atom).len();
            let kick = positive(n, 0.05, &mut seed);
            block.iter().zip(&kick).map(|(a, b)| a + b).collect()
        })
        .collect();
    let direction: Vec<Vec<Complex64>> = (0..sphere.atoms())
        .map(|atom| hermitian(sphere.columns(atom).len(), 1., &mut seed))
        .collect();
    let shifted = |step: f64| -> Vec<Vec<Complex64>> {
        state
            .iter()
            .zip(&direction)
            .map(|(a, d)| {
                a.iter()
                    .zip(d)
                    .map(|(x, y)| x + y * Complex64::new(step, 0.))
                    .collect()
            })
            .collect()
    };
    let at = sphere.evaluate(&ctx, p, &state).unwrap();
    assert!(
        at.energy().abs() > 1e-6,
        "the random density has a remainder"
    );
    let h = 1e-4;
    let plus = sphere.evaluate(&ctx, p, &shifted(h)).unwrap().energy();
    let minus = sphere.evaluate(&ctx, p, &shifted(-h)).unwrap().energy();
    let fd = (plus - minus) / (2. * h);
    let mut analytic = Complex64::default();
    for atom in 0..sphere.atoms() {
        let columns = sphere.columns(atom);
        let n = columns.len();
        for (a, &i) in columns.iter().enumerate() {
            for (b, &j) in columns.iter().enumerate() {
                analytic += at.operators[0][(i, j)] * direction[atom][a * n + b];
            }
        }
    }
    // `O[i, j] dP[j, i]`: the block is indexed `[row, column]` of P, so `dP[j, i] = d[b * n + a]`.
    let mut contraction = Complex64::default();
    for atom in 0..sphere.atoms() {
        let columns = sphere.columns(atom);
        let n = columns.len();
        for (a, &i) in columns.iter().enumerate() {
            for (b, &j) in columns.iter().enumerate() {
                contraction += at.operators[0][(i, j)] * direction[atom][b * n + a];
            }
        }
    }
    // The transposed pairing is a different number for a complex matrix: the check is not blind.
    assert!(
        (fd - analytic.re).abs() > 1e-3 * fd.abs().max(1e-3),
        "the control pairing {} agrees with {fd}",
        analytic.re
    );
    assert!(
        (fd - contraction.re).abs() < 1e-6 * fd.abs().max(1.),
        "dE/dstep {fd}, sum O[i,j] dP[j,i] {}",
        contraction.re
    );
    // The same for the real-harmonic route's energy of the same matrix.
    let mut full = DMatrix::<Complex64>::zeros(p, p);
    for atom in 0..sphere.atoms() {
        let columns = sphere.columns(atom);
        let n = columns.len();
        for (a, &i) in columns.iter().enumerate() {
            for (b, &j) in columns.iter().enumerate() {
                full[(i, j)] = state[atom][a * n + b];
            }
        }
    }
    let real = real_energy(&ctx, &record, &crystal, &full);
    assert!(
        (at.hartree - real).abs() < 1e-9 * at.hartree.abs().max(1e-3),
        "complex route {} Ha, real route {real} Ha",
        at.hartree
    );
}

/// The reference atom is the point of linearization: the energy remainders vanish there, Hartree
/// and xc alike, for the spin-summed and the spin-resolved state, and so do the operators: the
/// remainder is taken against the evaluator's own energy and potential at the reference
/// (`XcRemainder`), so the gap between its quadrature and the radial scheme of the dataset's
/// stored potential (about 1e-4 Ha for PBE) is not in it.
#[test]
fn the_remainders_vanish_at_the_reference_atom() {
    for spin in [false, true] {
        let (ctx, _, crystal) = built(false, spin);
        let sphere = crystal.sphere_hartree().unwrap().unwrap();
        let at = sphere
            .evaluate(&ctx, crystal.p, &sphere.reference_blocks())
            .unwrap();
        assert!(at.hartree.abs() < 1e-12, "Hartree {} Ha", at.hartree);
        assert!(at.xc.abs() < 1e-9, "xc {} Ha", at.xc);
        for operator in &at.operators {
            assert!(
                operator.norm() < 1e-9,
                "operator norm {} at the reference atom",
                operator.norm()
            );
        }
        assert_eq!(at.operators.len(), if spin { 2 } else { 1 });
    }
}

/// With two spin channels the operator of each channel is the derivative of the total energy with
/// respect to that channel's density matrix (random positive kicks, no SCF).
#[test]
fn the_spin_resolved_operators_are_the_derivatives_of_the_energy() {
    let (ctx, _, polarized) = built(false, true);
    let sphere = polarized.sphere_hartree().unwrap().unwrap();
    assert_eq!(sphere.channels(), 2);
    let p = polarized.p;
    let mut seed = 11u64;
    let state: Vec<Vec<Complex64>> = sphere
        .reference_blocks()
        .iter()
        .map(|block| {
            let n = (block.len() as f64).sqrt() as usize;
            let kick = positive(n, 0.05, &mut seed);
            block.iter().zip(&kick).map(|(a, b)| a + b).collect()
        })
        .collect();
    let at = sphere.evaluate(&ctx, p, &state).unwrap();
    assert!(at.xc.abs() > 1e-8, "the random density has an xc remainder");
    for channel in 0..2 {
        let direction: Vec<Vec<Complex64>> = (0..sphere.atoms())
            .map(|atom| hermitian(sphere.columns(atom).len(), 1., &mut seed))
            .collect();
        let shifted = |step: f64| -> Vec<Vec<Complex64>> {
            let mut next = state.clone();
            for atom in 0..sphere.atoms() {
                for (x, d) in next[atom * 2 + channel].iter_mut().zip(&direction[atom]) {
                    *x += d * Complex64::new(step, 0.);
                }
            }
            next
        };
        let h = 1e-4;
        let plus = sphere.evaluate(&ctx, p, &shifted(h)).unwrap().energy();
        let minus = sphere.evaluate(&ctx, p, &shifted(-h)).unwrap().energy();
        let fd = (plus - minus) / (2. * h);
        let mut contraction = Complex64::default();
        for atom in 0..sphere.atoms() {
            let columns = sphere.columns(atom);
            let n = columns.len();
            for (a, &i) in columns.iter().enumerate() {
                for (b, &j) in columns.iter().enumerate() {
                    contraction += at.operators[channel][(i, j)] * direction[atom][b * n + a];
                }
            }
        }
        assert!(
            (fd - contraction.re).abs() < 1e-6 * fd.abs().max(1e-2),
            "channel {channel}: dE/dstep {fd}, sum O[i,j] dP[j,i] {}",
            contraction.re
        );
    }
}

/// The wedge completes each spin channel's block: the spin-polarized reduced mesh gives the energy
/// and the sphere terms of the whole mesh.
#[test]
fn spin_polarized_wedge_completes_each_channel() {
    let whole = solved(false, true, 30);
    let wedge = solved(true, true, 30);
    assert!(
        (whole.result.energy - wedge.result.energy).abs() < 1e-6,
        "whole {} Ha, wedge {} Ha",
        whole.result.energy,
        wedge.result.energy
    );
    let (a, b) = (
        whole.result.sphere.as_ref().unwrap(),
        wedge.result.sphere.as_ref().unwrap(),
    );
    assert!((a.xc - b.xc).abs() < 1e-6, "xc {} vs {}", a.xc, b.xc);
    assert!(
        a.xc.abs() > 1e-6,
        "the sphere xc is part of the compared state"
    );
}
