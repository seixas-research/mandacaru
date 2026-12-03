//! The packed two-body tensor of a model (`molecular::two_body`): real orbitals store one number
//! per orbit of the eight-fold symmetry, equal to the dense transform at the orbit's
//! representative; complex and spinor tensors stay dense; the model's operator, ground energy and
//! saved Hamiltonian are those of the dense tensor.
use mandacaru_algebra::{Basis, Encoding, Operator};
use mandacaru_core::persistence::{Document, ModelDocument, HAMILTONIAN};
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_molecular::{
    integrals::{pair, Eri},
    transform::{self, Model},
    two_body::TwoBody,
    MolecularIntegrals, ScfOptions,
};
use mandacaru_paw::pair_leaves::PairCorrection;
use nalgebra::{DMatrix, SymmetricEigen};
use std::collections::BTreeMap;
use std::sync::Arc;

fn chain(ctx: &Context, atoms: usize) -> MolecularIntegrals {
    let positions = (0..atoms).map(|i| [3., 3., 2.2 + 0.9 * i as f64]).collect();
    let geometry = Geometry::new(
        vec![1; atoms],
        positions,
        [[6., 0., 0.], [0., 6., 0.], [0., 0., 7.5]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        r#"{"name":"HAO","virtual_orbitals":1}"#,
        "spectral",
        None,
        Default::default(),
    )
    .unwrap()
}

/// Deterministic numbers in `[-0.5, 0.5]`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

fn packed_table(ctx: &Context, m: usize, rng: &mut Rng) -> Eri {
    let pairs = m * (m + 1) / 2;
    let mut values = ctx.allocate::<f64>(pairs * (pairs + 1) / 2).unwrap();
    values
        .as_mut_slice()
        .iter_mut()
        .for_each(|v| *v = rng.next());
    Eri::Packed { m, values }
}

fn cholesky(ctx: &Context, m: usize, rank: usize, rng: &mut Rng) -> Eri {
    let pairs = m * (m + 1) / 2;
    let mut factors = ctx.allocate::<f64>(pairs * rank).unwrap();
    factors
        .as_mut_slice()
        .iter_mut()
        .for_each(|v| *v = rng.next());
    Eri::Cholesky {
        m,
        rank,
        factors: mandacaru_math::storage::RealSamples::Float64(factors),
        residual: None,
        pivots: ctx.allocate::<usize>(rank).unwrap(),
    }
}

fn augmented(ctx: &Context, m: usize, rng: &mut Rng) -> Eri {
    let leaves = (0..3)
        .map(|k| {
            let a = DMatrix::from_fn(m, m, |_, _| rng.next());
            (
                0.3 / (k + 1) as f64 * if k == 1 { -1. } else { 1. },
                0.5 * (&a + a.transpose()),
            )
        })
        .collect();
    Eri::Augmented {
        m,
        base: Arc::new(cholesky(ctx, m, 5, rng)),
        correction: Arc::new(PairCorrection::dense_only(leaves, ctx.reserve(0).unwrap())),
    }
}

fn real_orbitals(m: usize, n: usize, rng: &mut Rng) -> DMatrix<C64> {
    DMatrix::from_fn(m, n, |_, _| C64::new(rng.next(), 0.))
}

#[test]
fn a_real_tensor_packs_to_the_representatives_of_the_dense_transform() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut rng = Rng(11);
    let (m, n) = (7, 6);
    let eris = [
        ("packed table", packed_table(&ctx, m, &mut rng)),
        ("cholesky factors", cholesky(&ctx, m, 9, &mut rng)),
        ("augmented factors", augmented(&ctx, m, &mut rng)),
    ];
    let c = real_orbitals(m, n, &mut rng);
    for (name, eri) in &eris {
        let dense = transform::four(&ctx, eri, [&c; 4]).unwrap();
        let before = ctx.memory_used();
        let packed = transform::two_electron(&ctx, eri, &c).unwrap();
        // The tensor holds exactly its reservation: 231 numbers of 8 bytes for six orbitals.
        assert_eq!(ctx.memory_used() - before, packed.stored_bytes(), "{name}");
        assert_eq!(packed.stored_bytes(), 8 * 231, "{name}");
        assert!(packed.is_packed() && packed.n() == n, "{name}");
        assert_eq!(dense.as_slice().len() * 16, 20736);
        let mut worst = 0f64;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let d = dense.as_slice()[((p * n + q) * n + r) * n + s];
                        let g = packed.get(p, q, r, s);
                        assert_eq!(g.im, 0., "{name}");
                        worst = worst.max((d - g).norm());
                        if p >= r && q >= s && pair(p, r) >= pair(q, s) {
                            // The stored element of an orbit is the dense element at its
                            // representative, exactly.
                            assert_eq!(g.re, d.re, "{name} ({p}{q}{r}{s})");
                        }
                        for (a, b, e, f) in [
                            (r, q, p, s),
                            (p, s, r, q),
                            (r, s, p, q),
                            (q, p, s, r),
                            (s, p, q, r),
                            (q, r, s, p),
                            (s, r, q, p),
                        ] {
                            assert_eq!(packed.get(a, b, e, f), g, "{name}");
                        }
                    }
                }
            }
        }
        eprintln!("{name}: largest packed minus dense element {worst:.3e}");
        assert!(worst < 1e-13, "{name}: {worst:.3e}");
    }
    drop(eris);
    assert_eq!(ctx.memory_used(), 0);
}

/// The packed element of an orbit stands for all eight permutations of it, so a correction leaf
/// that is not symmetric (the factor is applied to both pairs alike) is refused by name on the
/// augmented route, as an asymmetric dense tensor is on the others.
#[test]
fn an_augmentation_leaf_that_is_not_symmetric_is_refused_by_name() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut rng = Rng(5);
    let (m, n) = (5, 4);
    let c = real_orbitals(m, n, &mut rng);
    let leaf = |a: DMatrix<f64>| Eri::Augmented {
        m,
        base: Arc::new(cholesky(&ctx, m, 3, &mut Rng(9))),
        correction: Arc::new(PairCorrection::dense_only(
            vec![(0.3, a)],
            ctx.reserve(0).unwrap(),
        )),
    };
    // A symmetric leaf packs.
    let symmetric = DMatrix::from_fn(m, m, |i, j| 1. + (i + j) as f64);
    assert!(transform::two_electron(&ctx, &leaf(symmetric), &c).is_ok());
    // An upper-triangular one does not, and the refusal names the factor.
    let skew = DMatrix::from_fn(m, m, |i, j| if i < j { 1. } else { 0.2 });
    let error = transform::two_electron(&ctx, &leaf(skew), &c)
        .expect_err("an asymmetric augmentation leaf cannot be packed");
    let text = error.to_string();
    println!("{text}");
    assert!(
        text.contains("augmentation factor") && text.contains("not symmetric"),
        "{text}"
    );
}

#[test]
fn complex_orbitals_and_spinor_models_keep_the_dense_tensor() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut rng = Rng(5);
    let m = 4;
    let eri = packed_table(&ctx, m, &mut rng);
    let c = DMatrix::from_fn(m, m, |_, _| C64::new(rng.next(), rng.next()));
    let dense = transform::four(&ctx, &eri, [&c; 4]).unwrap();
    let two = transform::two_electron(&ctx, &eri, &c).unwrap();
    assert!(!two.is_packed());
    assert_eq!(two.stored_bytes(), 16 * m * m * m * m);
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    assert_eq!(
                        two.get(p, q, r, s),
                        dense.as_slice()[((p * m + q) * m + r) * m + s]
                    );
                }
            }
        }
    }
    // A spinor model is never packed: a packed tensor is refused for it by name, and a dense one
    // keeps every element it was given.
    let one = |n: usize| ctx.allocate::<C64>(n * n).unwrap();
    let packed = TwoBody::packed(&ctx, 4, |_, _, _, _| 0.5).unwrap();
    assert!(Model::with_two(&ctx, 2, [1, 1], one(4), packed, 0., true).is_err());
    let values: Vec<C64> = (0..256).map(|_| C64::new(rng.next(), rng.next())).collect();
    let spinor = Model::new(
        &ctx,
        2,
        [1, 1],
        one(4),
        ctx.copy_slice(&values).unwrap(),
        0.,
        true,
    )
    .unwrap();
    assert!(!spinor.two.is_packed());
    let view = spinor.dense_two(&ctx, "a reader").unwrap();
    assert_eq!(&*view, values.as_slice());
    // A hand-built real tensor is kept as given, not repacked.
    let model = Model::new(
        &ctx,
        3,
        [1, 1],
        one(3),
        ctx.copy_slice(&values[..81]).unwrap(),
        0.,
        false,
    )
    .unwrap();
    assert!(!model.two.is_packed());
    // Element (p, q, r, s) = (1, 2, 0, 1) sits at ((1 * 3 + 2) * 3 + 0) * 3 + 1 = 46.
    assert_eq!(model.two.get(1, 2, 0, 1), values[46]);
    // A malformed tensor is refused.
    assert!(Model::new(
        &ctx,
        3,
        [1, 1],
        one(3),
        ctx.copy_slice(&values[..80]).unwrap(),
        0.,
        false
    )
    .is_err());
}

fn terms(operator: &Operator) -> BTreeMap<(u64, u64), (f64, f64)> {
    operator
        .terms
        .iter()
        .map(|t| ((t.x, t.z), (t.coefficient.re, t.coefficient.im)))
        .collect()
}

fn difference(a: &Operator, b: &Operator) -> f64 {
    let (a, b) = (terms(a), terms(b));
    a.keys()
        .chain(b.keys())
        .map(|k| {
            let x = a.get(k).copied().unwrap_or_default();
            let y = b.get(k).copied().unwrap_or_default();
            (x.0 - y.0).hypot(x.1 - y.1)
        })
        .fold(0., f64::max)
}

fn ground(ctx: &Context, model: &Model) -> f64 {
    let encoding = Encoding::new("jordan_wigner", 2 * model.m, model.particles).unwrap();
    let basis = Basis::new(ctx, &encoding, true).unwrap();
    let operator = model.operator(ctx, "jordan_wigner").unwrap();
    let d = basis.len();
    let dense = operator.dense(ctx, &basis).unwrap();
    let matrix = DMatrix::from_fn(d, d, |i, j| dense.as_slice()[i * d + j].re);
    SymmetricEigen::new(matrix).eigenvalues.min()
}

/// The model of the dense transform, the route a model took before the tensor was packed.
fn dense_twin(
    ctx: &Context,
    integrals: &MolecularIntegrals,
    model: &Model,
    c: &DMatrix<C64>,
) -> Model {
    let two = transform::four(ctx, &integrals.eri().unwrap(), [c; 4]).unwrap();
    Model::new(
        ctx,
        model.m,
        model.particles,
        ctx.copy_slice(model.one.as_slice()).unwrap(),
        two,
        model.constant,
        false,
    )
    .unwrap()
}

#[test]
fn a_packed_model_has_the_operator_and_the_ground_energy_of_the_dense_tensor() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let integrals = chain(&ctx, 2);
    let state = integrals
        .mean_field("rhf", [1, 1], &ScfOptions::default())
        .unwrap();
    let model = state.model(&integrals).unwrap();
    assert!(model.two.is_packed());
    let twin = dense_twin(&ctx, &integrals, &model, &state.model_orbitals);
    assert!(!twin.two.is_packed());
    let m = model.m;
    eprintln!(
        "{m} orbitals: dense {} bytes, packed {} bytes",
        twin.two.stored_bytes(),
        model.two.stored_bytes()
    );
    assert!(model.two.stored_bytes() < twin.two.stored_bytes() / 4);
    let mut worst = 0f64;
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    worst =
                        worst.max((model.two.get(p, q, r, s) - twin.two.get(p, q, r, s)).norm());
                }
            }
        }
    }
    eprintln!("largest element difference {worst:.3e}");
    assert!(worst < 1e-13);
    for mapping in ["jordan_wigner", "parity", "bravyi_kitaev"] {
        let a = model.operator(&ctx, mapping).unwrap();
        let b = twin.operator(&ctx, mapping).unwrap();
        let d = difference(&a, &b);
        eprintln!(
            "{mapping}: {} terms, largest coefficient difference {d:.3e}",
            a.terms.len()
        );
        assert!(d < 1e-12, "{mapping}: {d:.3e}");
    }
    let (e, e_twin) = (ground(&ctx, &model), ground(&ctx, &twin));
    eprintln!("ground energy {e:.12} against {e_twin:.12}");
    assert!((e - e_twin).abs() < 1e-12);
    // A frozen-core reduction of a packed model stays packed and keeps the physics.
    let active: Vec<usize> = (1..m).collect();
    let (reduced, reduced_twin) = (
        model.reduce(&ctx, &[0], &active).unwrap(),
        twin.reduce(&ctx, &[0], &active).unwrap(),
    );
    assert!(reduced.two.is_packed() && !reduced_twin.two.is_packed());
    assert!((reduced.constant - reduced_twin.constant).abs() < 1e-12);
    let d = difference(
        &reduced.operator(&ctx, "jordan_wigner").unwrap(),
        &reduced_twin.operator(&ctx, "jordan_wigner").unwrap(),
    );
    assert!(d < 1e-12, "{d:.3e}");
    // The dense reader expands under the context and refuses nothing it can hold.
    let before = ctx.memory_used();
    let view = model.dense_two(&ctx, "a reader").unwrap();
    assert_eq!(view.len(), m * m * m * m);
    assert_eq!(ctx.memory_used() - before, 16 * m * m * m * m);
    drop(view);
    assert_eq!(ctx.memory_used(), before);
}

#[test]
fn a_packed_model_saves_the_same_hamiltonian_file() {
    use mandacaru_parquet::Codec;
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let integrals = chain(&ctx, 2);
    let state = integrals
        .mean_field("rhf", [1, 1], &ScfOptions::default())
        .unwrap();
    let model = state.model(&integrals).unwrap();
    let twin = dense_twin(&ctx, &integrals, &model, &state.model_orbitals);
    let dir = std::env::temp_dir().join(format!("mandacaru_two_body_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (parquet, json) = (dir.join("h.parquet"), dir.join("h.json"));
    model
        .save_parquet(&ctx, &parquet, "jordan_wigner", Codec::Zstd)
        .unwrap();
    model.save(&ctx, &json, "jordan_wigner").unwrap();
    let want = twin.document(&ctx, "jordan_wigner").unwrap();
    let table = |document: &Document| -> BTreeMap<String, (f64, f64)> {
        document.payload()["terms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                (
                    t[0].as_str().unwrap().to_string(),
                    (t[1].as_f64().unwrap(), t[2].as_f64().unwrap()),
                )
            })
            .collect()
    };
    let want = table(&want);
    for path in [&parquet, &json] {
        let read = Document::read(&ctx, path, HAMILTONIAN).unwrap();
        let got = table(&read);
        assert_eq!(got.len(), want.len());
        let worst = want
            .iter()
            .map(|(label, w)| {
                let g = got[label];
                (g.0 - w.0).hypot(g.1 - w.1)
            })
            .fold(0., f64::max);
        eprintln!(
            "{}: {} terms, largest difference {worst:.3e}",
            path.display(),
            got.len()
        );
        assert!(worst < 1e-12);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
