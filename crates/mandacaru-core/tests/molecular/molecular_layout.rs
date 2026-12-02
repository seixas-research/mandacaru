//! A molecular calculation does not depend on how many workers run it: the ground-state SCF
//! (restricted, unrestricted, Kohn-Sham, spinor), the Cholesky factorization of the Coulomb
//! integrals built from the grid, and the active-space transforms give the same bits at one, two
//! and four threads and under two layouts of the processors. Every sum is over units the problem
//! fixes and is combined in a fixed order, so the comparison is exact (`to_bits`), never a
//! tolerance. The crystal counterpart is `periodic_layout`; excitations and forces have their own
//! thread tests in `molecular_excitations` and `paw_forces`.
//!
//! A comparison of serial runs would pass for one of parallel runs, so every run on a context of
//! more than one processor must have started a parallel region (`workers_peak() > 1`), and the
//! systems are sized past the thresholds below which a kernel stays on one worker: the padded
//! transform of a Poisson solve of 32768 points (every system here), and the split of the Coulomb
//! column projection from 32 orbitals (only the generated-orbital chains of seven and eight
//! atoms; the other systems have 16 to 30 orbitals, and the PAW ones also run the per-atom
//! sphere regions on several workers).
use crate::paw_forces_support;
use crate::paw_molecular_support;

use mandacaru_math::{Context, Error, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::double_factorized::Representation;
use mandacaru_molecular::integrals::Eri;
use mandacaru_molecular::{transform, MeanField, MolecularIntegrals, ScfOptions};
use nalgebra::DMatrix;
use std::sync::Arc;

const BOHR: f64 = 0.529177210903;

/// One named list of numbers a run produces.
type Item = (String, Vec<f64>);

/// A fresh context for every width and layout compared, with the label the failure names. The
/// processor count is `kpts * bands * threads`; the last two reach the same kernels through a
/// layout and give widths (three, four) that a plain thread count of the list does not repeat.
fn contexts() -> Vec<(&'static str, Context)> {
    let new = |threads| Context::new(Some(threads), 1 << 30).unwrap();
    vec![
        ("1 thread", new(1)),
        ("2 threads", new(2)),
        ("4 threads", new(4)),
        ("1 thread x 3 bands", new(1).with_layout(1, 3).unwrap()),
        (
            "2 threads x 2 k-point lanes",
            new(2).with_layout(2, 1).unwrap(),
        ),
    ]
}

/// Runs `calculation` on a context of every width and layout and requires the numbers it returns
/// to agree bit for bit with those of one thread. A calculation drops everything it built before
/// it returns, so each context's budget must be back to zero.
fn require_bitwise(what: &str, calculation: impl Fn(&Context) -> Vec<Item>) {
    let mut runs: Vec<(&str, Vec<Item>)> = Vec::new();
    for (label, ctx) in contexts() {
        let items = calculation(&ctx);
        println!(
            "{what} on {label}: {} parallel regions, at most {} workers at once",
            ctx.workers_total(),
            ctx.workers_peak()
        );
        assert_eq!(ctx.memory_used(), 0, "{what} on {label} leaks its budget");
        // The workers are the context's pool: no region, the per-atom ones included, starts more
        // than the layout has processors.
        assert!(
            ctx.workers_peak() <= ctx.layout().workers(),
            "{what} on {label} ran {} workers at once on {} processors",
            ctx.workers_peak(),
            ctx.layout().workers()
        );
        if ctx.layout().workers() > 1 {
            assert!(
                ctx.workers_peak() > 1,
                "{what} on {label} never ran two workers at once: the comparison would be of \
                 serial runs"
            );
        } else {
            assert_eq!(
                ctx.workers_peak(),
                0,
                "{what} on {label}: the reference ran a parallel region"
            );
        }
        runs.push((label, items));
    }
    let (reference_label, reference) = &runs[0];
    assert!(
        reference.iter().any(|(_, values)| !values.is_empty()),
        "{what}: nothing was compared"
    );
    let mut differences = Vec::new();
    for (label, items) in &runs[1..] {
        assert_eq!(
            items.iter().map(|(name, _)| name).collect::<Vec<_>>(),
            reference.iter().map(|(name, _)| name).collect::<Vec<_>>(),
            "{what} on {label}: a different set of results"
        );
        for ((name, a), (_, b)) in reference.iter().zip(items) {
            if a.len() != b.len() {
                differences.push(format!(
                    "{label}: {name} has {} numbers against {}",
                    b.len(),
                    a.len()
                ));
                continue;
            }
            let apart: Vec<usize> = (0..a.len())
                .filter(|&k| a[k].to_bits() != b[k].to_bits())
                .collect();
            if let Some(&first) = apart.first() {
                let worst = apart
                    .iter()
                    .map(|&k| (a[k] - b[k]).abs())
                    .fold(0., f64::max);
                differences.push(format!(
                    "{label}: {name} differs in {} of {} numbers (first at {first}: {:e} against \
                     {:e}, largest {worst:.3e})",
                    apart.len(),
                    a.len(),
                    b[first],
                    a[first]
                ));
            }
        }
    }
    // A digest of every compared bit (FNV-1a), printed so that two builds of the library can be
    // compared by their output lines: equal digests are equal bits.
    let digest = reference.iter().flat_map(|(_, values)| values.iter()).fold(
        0xcbf2_9ce4_8422_2325u64,
        |hash, value| {
            value.to_bits().to_le_bytes().iter().fold(hash, |h, byte| {
                (h ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
            })
        },
    );
    println!(
        "{what}: {} results, {} numbers, identical on {} layouts, digest {digest:016x}",
        reference.len(),
        reference.iter().map(|(_, v)| v.len()).sum::<usize>(),
        runs.len()
    );
    assert!(
        differences.is_empty(),
        "{what} is not bit-identical to {reference_label}:\n{}",
        differences.join("\n")
    );
}

fn real(name: &str, values: &[f64]) -> Item {
    (name.to_string(), values.to_vec())
}
fn matrix(name: &str, m: &DMatrix<f64>) -> Item {
    (name.to_string(), m.as_slice().to_vec())
}
fn complex(name: &str, values: impl Iterator<Item = mandacaru_math::C64>) -> Item {
    (
        name.to_string(),
        values.flat_map(|v| [v.re, v.im]).collect(),
    )
}

/// Every number a converged mean-field state holds: the energies and their parts, the orbital
/// energies and occupations, the density matrices and orbitals, and the whole iteration history.
fn state_items(label: &str, state: &MeanField) -> Vec<Item> {
    assert!(state.converged, "{label} did not converge");
    let mut items = vec![real(
        &format!("{label} energies"),
        &[
            state.electronic_energy,
            state.reference_energy,
            state.hartree_energy,
            state.xc_energy,
            state.entropy_energy,
            state.kramers_pairing,
        ],
    )];
    let history: Vec<f64> = state
        .iterations
        .iter()
        .flat_map(|i| {
            [
                i.iteration as f64,
                i.energy,
                i.delta.unwrap_or(0.),
                i.residual,
            ]
        })
        .collect();
    items.push(real(&format!("{label} history"), &history));
    for (spin, levels) in state.energies.iter().enumerate() {
        items.push(real(&format!("{label} levels {spin}"), levels));
    }
    for (spin, occupation) in state.occupations.iter().enumerate() {
        items.push(real(&format!("{label} occupations {spin}"), occupation));
    }
    for (spin, d) in state.densities.iter().enumerate() {
        items.push(complex(
            &format!("{label} density {spin}"),
            d.iter().copied(),
        ));
    }
    for (spin, c) in state.coefficients.iter().enumerate() {
        items.push(complex(
            &format!("{label} orbitals {spin}"),
            c.iter().copied(),
        ));
    }
    items.push(real(
        &format!("{label} natural occupations"),
        &state.natural_occupations,
    ));
    items.push(complex(
        &format!("{label} model orbitals"),
        state.model_orbitals.iter().copied(),
    ));
    items
}

/// The one-body matrices of the basis and the nuclear repulsion, which every SCF starts from.
fn one_body_items(integrals: &MolecularIntegrals) -> Vec<Item> {
    vec![
        real("overlap", integrals.overlap.as_slice()),
        real("kinetic", integrals.kinetic.as_slice()),
        real("potential", integrals.potential.as_slice()),
        real("one-body", integrals.one.as_slice()),
        matrix("Loewdin", &integrals.lowdin),
        real("nuclear", &[integrals.nuclear]),
    ]
}

/// A zigzag chain of `atoms` hydrogen atoms (0.9 Angstrom apart along z, 0.3 off the axis in
/// turn, so no orbital pair is degenerate by symmetry) carrying generated hydrogen-like orbitals
/// (`HAO`) with `virtual_orbitals` empty shells on every atom (five functions per atom with two),
/// on a 0.5 Angstrom grid. The box is wide enough that the padded transform of the Poisson solve
/// has more points than the 32768 below which it runs on one worker.
fn chain(
    ctx: &Context,
    atoms: usize,
    virtual_orbitals: usize,
    tolerance: Option<f64>,
) -> MolecularIntegrals {
    let positions: Vec<[f64; 3]> = (0..atoms)
        .map(|i| [3.5 + 0.3 * (i % 2) as f64, 3.5, 2.2 + 0.9 * i as f64])
        .collect();
    let length = 4.4 + 0.9 * (atoms - 1) as f64;
    let geometry = Geometry::new(
        vec![1; atoms],
        positions,
        [[7., 0., 0.], [0., 7., 0.], [0., 0., length]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.5 / BOHR; 3], false, false).unwrap();
    let base = MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        &format!(r#"{{"name":"HAO","virtual_orbitals":{virtual_orbitals}}}"#),
        "spectral",
        tolerance,
        Default::default(),
    )
    .unwrap();
    println!(
        "H{atoms} chain: grid {:?}, {} orbitals",
        base.grid.index.shape(),
        base.m()
    );
    base
}

fn scf() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        max_iterations: 200,
        ..Default::default()
    }
}

#[test]
fn closed_shell_scf_on_generated_orbitals_is_bitwise_the_same_on_every_layout() {
    require_bitwise("HAO H8 RHF, LDA and PBE", |ctx| {
        let base = chain(ctx, 8, 2, None);
        let mut items = one_body_items(&base);
        let rhf = base.mean_field("rhf", [4, 4], &scf()).unwrap();
        items.extend(state_items("rhf", &rhf));
        for functional in ["lda", "pbe"] {
            let ks = base.kohn_sham(functional, [4, 4], false, &scf()).unwrap();
            items.extend(state_items(functional, &ks));
        }
        items
    });
}

#[test]
fn open_shell_scf_on_generated_orbitals_is_bitwise_the_same_on_every_layout() {
    require_bitwise("HAO H7 UHF, LDA and PBE", |ctx| {
        let base = chain(ctx, 7, 2, None);
        let mut items = Vec::new();
        let uhf = base.mean_field("uhf", [4, 3], &scf()).unwrap();
        items.extend(state_items("uhf", &uhf));
        for functional in ["lda", "pbe"] {
            let ks = base.kohn_sham(functional, [4, 3], true, &scf()).unwrap();
            items.extend(state_items(functional, &ks));
        }
        items
    });
}

/// A zigzag chain of `atoms` of the synthetic PAW-LCAO hydrogen of the force tests (four
/// functions each), `functional` the one of its dataset.
fn paw_chain(ctx: &Context, atoms: usize, functional: &str) -> MolecularIntegrals {
    let positions: Vec<[f64; 3]> = (0..atoms)
        .map(|i| {
            [
                0.25 * (i % 2) as f64,
                0.,
                -0.85 * (atoms - 1) as f64 + 1.7 * i as f64,
            ]
        })
        .collect();
    paw_forces_support::synthetic::integrals(ctx, &positions, functional)
}

#[test]
fn closed_shell_scf_on_paw_orbitals_is_bitwise_the_same_on_every_layout() {
    require_bitwise("PAW H6 RHF, LDA and PBE", |ctx| {
        let mut items = Vec::new();
        let base = paw_chain(ctx, 6, "lda");
        items.extend(one_body_items(&base));
        let rhf = base.mean_field("rhf", [3, 3], &scf()).unwrap();
        items.extend(state_items("rhf", &rhf));
        let lda = base.kohn_sham("lda", [3, 3], false, &scf()).unwrap();
        items.extend(state_items("lda", &lda));
        drop((rhf, lda, base));
        let base = paw_chain(ctx, 6, "pbe");
        let pbe = base.kohn_sham("pbe", [3, 3], false, &scf()).unwrap();
        items.extend(state_items("pbe", &pbe));
        items
    });
}

#[test]
fn the_per_atom_regions_of_a_paw_molecule_never_start_more_workers_than_the_width() {
    // Six atoms on two threads: one region per atom of the setup (the projector frames, the
    // compensation couplings) used to start a thread per atom, six at once.
    require_bitwise("PAW H6 one-body matrices", |ctx| {
        one_body_items(&paw_chain(ctx, 6, "lda"))
    });
}

#[test]
fn open_shell_scf_on_paw_orbitals_is_bitwise_the_same_on_every_layout() {
    require_bitwise("PAW H5 UHF, LDA and PBE", |ctx| {
        let mut items = Vec::new();
        let base = paw_chain(ctx, 5, "lda");
        let uhf = base.mean_field("uhf", [3, 2], &scf()).unwrap();
        items.extend(state_items("uhf", &uhf));
        let lda = base.kohn_sham("lda", [3, 2], true, &scf()).unwrap();
        items.extend(state_items("lda", &lda));
        drop((uhf, lda, base));
        let base = paw_chain(ctx, 5, "pbe");
        let pbe = base.kohn_sham("pbe", [3, 2], true, &scf()).unwrap();
        items.extend(state_items("pbe", &pbe));
        items
    });
}

#[test]
fn spinor_scf_is_bitwise_the_same_on_every_layout() {
    require_bitwise("generalized Hartree-Fock on HAO H6", |ctx| {
        // One empty shell per atom: the spinor has 24 orbitals, on the grid of the six-atom chain.
        let base = chain(ctx, 6, 1, None);
        let ghf = base.mean_field("ghf", [3, 3], &scf()).unwrap();
        state_items("ghf", &ghf)
    });
    require_bitwise("spinor LDA and PBE on PAW H2", |ctx| {
        let mut items = Vec::new();
        let positions = [[0., 0., -0.8], [0., 0., 0.8]];
        for functional in ["lda", "pbe"] {
            let base = paw_molecular_support::integrals(ctx, &positions, "dual");
            let spinor = base.spinor_kohn_sham(functional, 2, &scf()).unwrap();
            items.extend(state_items(&format!("spinor {functional}"), &spinor));
        }
        items
    });
}

/// Every Cholesky vector of `eri` (the base factors under an augmentation), its pivots and its
/// residual and, when `tensor` is set, every element of the whole two-electron tensor it
/// represents (the augmentation's included).
fn eri_items(eri: &Arc<Eri>, tensor: bool) -> Vec<Item> {
    let m = eri.m();
    let base = match eri.as_ref() {
        Eri::Augmented { base, .. } => base,
        _ => eri,
    };
    let rank = base.factor_count().expect("a Cholesky factorization");
    let pivots: Vec<f64> = base
        .pivots()
        .expect("pivots")
        .iter()
        .map(|&p| p as f64)
        .collect();
    let mut items = vec![real("pivots", &pivots), real("rank", &[rank as f64])];
    if let Eri::Cholesky { residual, .. } = base.as_ref() {
        items.push(real("residual", &[residual.unwrap_or(f64::NAN)]));
    }
    for k in 0..rank {
        items.push(matrix(&format!("vector {k}"), &base.factor(k)));
    }
    if tensor {
        let mut values = Vec::with_capacity(m.pow(4));
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        values.push(eri.value(p, q, r, s));
                    }
                }
            }
        }
        items.push(real("tensor", &values));
    }
    items
}

#[test]
fn the_cholesky_vectors_and_pivots_from_the_grid_are_bitwise_the_same_on_every_layout() {
    // A loose and a tight tolerance: the second keeps many more pivots.
    for tolerance in [1e-3, 1e-8] {
        require_bitwise(&format!("HAO H7 Cholesky at {tolerance:e}"), |ctx| {
            let base = chain(ctx, 7, 2, Some(tolerance));
            let eri = base.eri().unwrap();
            let items = eri_items(&eri, false);
            println!("tolerance {tolerance:e}: {} pivots", items[0].1.len());
            assert!(items[0].1.len() > 1);
            items
        });
    }
}

#[test]
fn the_augmented_coulomb_factors_of_paw_orbitals_are_bitwise_the_same_on_every_layout() {
    require_bitwise("PAW H4 Cholesky and augmentation", |ctx| {
        let base = paw_chain(ctx, 4, "lda");
        let eri = base.eri().unwrap();
        assert!(matches!(eri.as_ref(), Eri::Augmented { .. }));
        eri_items(&eri, true)
    });
}

fn operator_items(label: &str, operator: &mandacaru_algebra::Operator) -> Vec<Item> {
    let strings: Vec<f64> = operator
        .terms
        .iter()
        .flat_map(|t| [t.x as f64, t.z as f64])
        .collect();
    vec![
        real(&format!("{label} strings"), &strings),
        complex(
            &format!("{label} coefficients"),
            operator.terms.iter().map(|t| t.coefficient),
        ),
    ]
}

const ACTIVE_SPACE: &str = r#"{"orbitals": 5, "frozen": [0]}"#;

#[test]
fn the_active_space_transform_is_bitwise_the_same_on_every_layout() {
    // The Coulomb factors of generated orbitals, then those of a PAW basis with their augmentation.
    require_bitwise("four-index transforms of H6 HAO and H4 PAW", |ctx| {
        let mut items = Vec::new();
        let base = chain(ctx, 6, 2, Some(1e-6));
        let state = base.mean_field("rhf", [3, 3], &scf()).unwrap();
        items.extend(transform_items(ctx, &base, &state, "HAO"));
        drop((state, base));
        let base = paw_chain(ctx, 4, "lda");
        let state = base.mean_field("rhf", [2, 2], &scf()).unwrap();
        items.extend(transform_items(ctx, &base, &state, "PAW"));
        items
    });
}

/// The four-index transforms of the Coulomb factors of `base` into the orbitals of `state` (all
/// of them, then four different sets), the packed two-electron tensor of the same orbitals, and
/// the dense active model with its qubit operator.
fn transform_items(
    ctx: &Context,
    base: &MolecularIntegrals,
    state: &MeanField,
    kind: &str,
) -> Vec<Item> {
    let eri = base.eri().unwrap();
    let c = &state.model_orbitals;
    let n = c.ncols();
    let mut items = Vec::new();
    let four = transform::four(ctx, &eri, [c, c, c, c]).unwrap();
    items.push(complex(
        &format!("{kind} four"),
        four.as_slice().iter().copied(),
    ));
    let head = c.columns(0, n / 2 + 1).into_owned();
    let tail = c.columns(n / 2 - 1, n - n / 2 + 1).into_owned();
    let mixed = transform::four(ctx, &eri, [&head, &tail, &tail, &head]).unwrap();
    items.push(complex(
        &format!("{kind} four mixed"),
        mixed.as_slice().iter().copied(),
    ));
    let packed = transform::two_electron(ctx, &eri, c).unwrap();
    let mut values = Vec::with_capacity(n.pow(4));
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    values.push(packed.get(p, q, r, s));
                }
            }
        }
    }
    items.push(complex(&format!("{kind} two-electron"), values.into_iter()));
    let dense = state.active_model(base, ACTIVE_SPACE).unwrap();
    items.push(complex(
        &format!("{kind} active one-body"),
        dense.one.as_slice().iter().copied(),
    ));
    let operator = dense.operator(ctx, "jordan_wigner").unwrap();
    items.extend(operator_items(&format!("{kind} active"), &operator));
    items
}

#[test]
fn the_double_factorized_leaves_are_bitwise_the_same_on_every_layout() {
    // The Cholesky leaves of generated orbitals, whole and truncated, then the augmentation
    // leaves a PAW basis adds to them.
    require_bitwise("double-factorized leaves of H6 HAO and H4 PAW", |ctx| {
        let mut items = Vec::new();
        let base = chain(ctx, 6, 2, Some(1e-6));
        let state = base.mean_field("rhf", [3, 3], &scf()).unwrap();
        for truncation in [0., 1e-4] {
            items.extend(leaf_items(ctx, &base, &state, "HAO", truncation));
        }
        drop((state, base));
        let base = paw_chain(ctx, 4, "lda");
        let state = base.mean_field("rhf", [2, 2], &scf()).unwrap();
        for truncation in [0., 1e-4] {
            items.extend(leaf_items(ctx, &base, &state, "PAW", truncation));
        }
        items
    });
}

/// The double-factorized active model of `state` at `truncation`: its leaves' eigenvalues and
/// eigenvectors, the counts the truncation kept, and the qubit operator it builds.
fn leaf_items(
    ctx: &Context,
    base: &MolecularIntegrals,
    state: &MeanField,
    kind: &str,
    truncation: f64,
) -> Vec<Item> {
    let representation = Representation::DoubleFactorized { truncation };
    let model = state
        .active_model_with(base, ACTIVE_SPACE, representation)
        .unwrap();
    let factorized = model.factorized.as_ref().expect("a factorized model");
    let label = format!("{kind} tau {truncation:e}");
    let counts = [
        factorized.leaves.len() as f64,
        factorized.kept as f64,
        factorized.error_bound,
    ];
    let mut items = vec![real(&format!("{label} counts"), &counts)];
    for (l, leaf) in factorized.leaves.iter().enumerate() {
        items.push(real(&format!("{label} leaf {l} values"), &leaf.values));
        items.push(matrix(&format!("{label} leaf {l} vectors"), &leaf.vectors));
    }
    let operator = model.operator(ctx, "jordan_wigner").unwrap();
    items.extend(operator_items(&label, &operator));
    items
}

#[test]
fn the_replayed_coulomb_pivots_are_bitwise_the_same_on_every_layout() {
    // The pivots of the first factorization are replayed at the same geometry: the columns are
    // known in advance and every lane computes the next ones.
    require_bitwise("HAO H7 replayed Cholesky pivots", |ctx| {
        let base = chain(ctx, 7, 2, Some(1e-5));
        let replayed = base
            .at_geometry_with_fixed_pivots(base.geometry.clone())
            .unwrap();
        let items = eri_items(&replayed.eri().unwrap(), false);
        assert!(items[0].1.len() > 1);
        items
    });
}

/// Every term of a gradient and its total.
fn gradient_items(label: &str, gradient: &mandacaru_molecular::forces::Gradient) -> Vec<Item> {
    let mut items = vec![real(&format!("{label} total"), gradient.total.as_slice())];
    for (name, values) in &gradient.terms {
        items.push(real(&format!("{label} {name}"), values.as_slice()));
    }
    items
}

#[test]
fn the_force_of_a_paw_molecule_is_bitwise_the_same_on_every_layout() {
    // The analytic force of a converged state (the short-range sphere, the projections, the
    // compensation charges) and the fixed-density gradient of two symmetric densities, which
    // forms the pair integrals of the spheres and the derivative samples of the projections.
    require_bitwise("PAW H4 forces, LDA", |ctx| {
        let base = paw_chain(ctx, 4, "lda");
        let state = base.kohn_sham("lda", [2, 2], false, &scf()).unwrap();
        let mut items = gradient_items("lda", &base.gradient(&state).unwrap());
        let m = base.m();
        let densities = mandacaru_molecular::variational_gradient::FixedDensities {
            one: DMatrix::from_fn(m, m, |i, j| 1. / (1. + i.abs_diff(j) as f64)),
            weighted: DMatrix::from_fn(m, m, |i, j| 0.5 / (1. + (i + j) as f64)),
            frame: DMatrix::zeros(m, 0),
            two: Vec::new(),
            cluster_frame: None,
        };
        items.extend(gradient_items(
            "fixed",
            &base.fixed_density_gradient(&densities).unwrap(),
        ));
        items
    });
}

#[test]
fn a_paw_force_that_does_not_fit_the_budget_raises_budget_and_gives_the_memory_back() {
    // With 64 KiB of the budget left the force is refused by name (`Budget`, not a panic), the
    // budget returns to what was held, and the same call gives the same bits once the hold is
    // dropped. Which reservation refuses first is not pinned here; the spheres' window and nodes
    // are pinned by the unit tests of `paw::pieces`.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = paw_chain(&ctx, 4, "lda");
    let state = base.kohn_sham("lda", [2, 2], false, &scf()).unwrap();
    let bits = |gradient: &mandacaru_molecular::forces::Gradient| -> Vec<u64> {
        gradient
            .total
            .as_slice()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    };
    let reference = bits(&base.gradient(&state).unwrap());
    let before = ctx.memory_used();
    let hold = ctx
        .reserve(ctx.memory_limit() - before - (64 << 10))
        .unwrap();
    let refused = base.gradient(&state);
    assert!(
        matches!(refused, Err(Error::Budget { .. })),
        "a force with 64 KiB of budget left must raise Budget"
    );
    assert_eq!(ctx.memory_used(), before + hold.bytes());
    drop(hold);
    assert_eq!(ctx.memory_used(), before);
    assert_eq!(bits(&base.gradient(&state).unwrap()), reference);
}
