//! Crystal-momentum conservation modulo a reciprocal lattice vector (umklapp) on k meshes beyond
//! Gamma: `k_p + k_q = k_r + k_s + G`. The momentum of each Bloch orbital is measured here from
//! the orbital itself (its eigenvalue under the one-cell translation of each lattice vector), not
//! read from the labels of the model, and the full two-body transform of those orbitals is
//! classified with plain integer arithmetic (`%` of the raw sum, no `rem_euclid`): the elements
//! the rule forbids are at the noise of the Coulomb factorization, the elements it allows by an
//! umklapp are present and large, and the selected build is the full transform on every allowed
//! element. "Umklapp" here is a raw sum `k_p + k_q - k_r - k_s` of labels in `0..N` that is a
//! nonzero multiple of `N` on some axis; the count depends on that zone choice, the rule does not.
use super::bloch_momentum_blocks::{chain, PLAIN};
use mandacaru_algebra::{CrystalMomentum, MomentumBlocks};
use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, C64};
use mandacaru_molecular::{
    double_factorized::{momentum_pairings, Representation},
    transform, MeanField, MolecularIntegrals, ScfOptions,
};
use mandacaru_quantum::{ModelProblem, SolveOptions};
use nalgebra::DMatrix;
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::PI;

const BOHR: f64 = 0.529177210903;

/// A layer of H2 dimers on an oblique (hexagonal, 120 degrees) lattice: the lattice vectors are
/// not orthogonal, and the third axis is the vacuum box. `mesh` supercells of it.
fn hexagonal_layer(ctx: &Context, mesh: [usize; 3]) -> (MolecularIntegrals, MeanField) {
    let primitive = Geometry::new(
        vec![1, 1],
        vec![[0., 0., 0.], [0.74, 0., 0.]],
        [[3.0, 0., 0.], [-1.5, 2.598_076_211, 0.], [0., 0., 5.]],
        [true, true, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let integrals = MolecularIntegrals::supercell(
        ctx,
        &primitive,
        mesh,
        PLAIN,
        0.45 / BOHR,
        None,
        Precision::Float64,
    )
    .unwrap();
    let cells = mesh.iter().product::<usize>();
    let rhf = integrals
        .mean_field(
            "rhf",
            [cells, cells],
            &ScfOptions {
                tolerance: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(rhf.converged);
    (integrals, rhf)
}

/// The crystal momentum of each column of `c` (orbitals over the orthonormal frame), measured:
/// the one-cell translation along each lattice vector is the permutation of the supercell
/// orbitals that moves each one into the next cell (the Lowdin frame commutes with it), a Bloch
/// orbital is its eigenvector, and the eigenvalue is `exp(-2 pi i q / N)`. Returns the integers
/// `q` in `0..N` per axis and the worst defect of the premise (the modulus of an eigenvalue from
/// 1, the residual of the eigenvector equation, the phase from a multiple of `2 pi / N`).
fn measured_momenta(integrals: &MolecularIntegrals, c: &DMatrix<C64>) -> (Vec<[i64; 3]>, f64) {
    let supercell = integrals.supercell.as_ref().unwrap();
    let cells = supercell.orbital_cells(&integrals.basis).unwrap();
    let mesh = supercell.mesh;
    let m = cells.cell.len();
    let lookup: HashMap<(usize, usize), usize> = (0..m)
        .map(|mu| ((cells.cell[mu], cells.orbital[mu]), mu))
        .collect();
    let unflatten = |flat: usize| {
        [
            flat / (mesh[1] * mesh[2]),
            (flat / mesh[2]) % mesh[1],
            flat % mesh[2],
        ]
    };
    let flatten = |t: [usize; 3]| (t[0] * mesh[1] + t[1]) * mesh[2] + t[2];
    let mut out = vec![[0i64; 3]; c.ncols()];
    let mut defect = 0f64;
    for axis in 0..3 {
        let next: Vec<usize> = (0..m)
            .map(|mu| {
                let mut t = unflatten(cells.cell[mu]);
                t[axis] = (t[axis] + 1) % mesh[axis];
                lookup[&(flatten(t), cells.orbital[mu])]
            })
            .collect();
        for (p, slot) in out.iter_mut().enumerate() {
            let lambda: C64 = (0..m).map(|mu| c[(next[mu], p)].conj() * c[(mu, p)]).sum();
            let residual = (0..m)
                .map(|mu| (c[(mu, p)] - lambda * c[(next[mu], p)]).norm())
                .fold(0f64, f64::max);
            let fraction = -lambda.arg() * mesh[axis] as f64 / (2. * PI);
            let q = fraction.round();
            defect = defect
                .max((lambda.norm() - 1.).abs())
                .max(residual)
                .max((fraction - q).abs());
            slot[axis] = (q as i64).rem_euclid(mesh[axis] as i64);
        }
    }
    (out, defect)
}

/// What the full two-body transform of the Bloch orbitals of a supercell says about the rule.
struct Census {
    n: usize,
    mesh: [usize; 3],
    defect: f64,
    labels_are_measured: bool,
    labels_are_negated: bool,
    forbidden: (u64, f64),
    straight: (u64, f64),
    umklapp: (u64, f64),
    umklapp_large: u64,
    /// Elements above 1e-3 that the rule with the extents of the first two axes exchanged would
    /// call forbidden: what a mix-up of the axes costs.
    swapped_large: u64,
    rule_disagreements: u64,
    model_not_identical: u64,
    model_not_zero: u64,
}

/// The census of `rhf`'s k-space model on `integrals`: every element of the full transform of the
/// model's own orbitals, classified from the measured momenta.
fn census(ctx: &Context, integrals: &MolecularIntegrals, rhf: &MeanField) -> Census {
    let (model, momentum) = rhf
        .bloch_model(integrals, None, Representation::Dense)
        .unwrap();
    let c = model.bloch_orbitals.as_ref().unwrap();
    let n = c.ncols();
    let mesh = integrals.supercell.as_ref().unwrap().mesh;
    assert_eq!(momentum.mesh, mesh);
    let (measured, defect) = measured_momenta(integrals, c);
    let negated =
        |k: &[i64; 3]| -> [i64; 3] { std::array::from_fn(|a| (-k[a]).rem_euclid(mesh[a] as i64)) };
    let labels_are_measured = momentum.orbital_k == measured;
    let labels_are_negated = momentum
        .orbital_k
        .iter()
        .zip(&measured)
        .all(|(l, k)| *l == negated(k));
    let eri = integrals.eri().unwrap();
    let full = transform::four(ctx, &eri, [c; 4]).unwrap();
    let two = model.two_body("the umklapp census").unwrap();
    let mut out = Census {
        n,
        mesh,
        defect,
        labels_are_measured,
        labels_are_negated,
        forbidden: (0, 0.),
        straight: (0, 0.),
        umklapp: (0, 0.),
        umklapp_large: 0,
        swapped_large: 0,
        rule_disagreements: 0,
        model_not_identical: 0,
        model_not_zero: 0,
    };
    let swapped = [mesh[1], mesh[0], mesh[2]];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let raw: [i64; 3] = std::array::from_fn(|a| {
                        measured[p][a] + measured[q][a] - measured[r][a] - measured[s][a]
                    });
                    let allowed = (0..3).all(|a| raw[a] % mesh[a] as i64 == 0);
                    let old = full.as_slice()[((p * n + q) * n + r) * n + s];
                    let new = two.get(p, q, r, s);
                    let size = old.norm();
                    let swapped_allows = (0..3).all(|a| raw[a] % swapped[a] as i64 == 0);
                    out.swapped_large += u64::from(size > 1e-3 && !swapped_allows);
                    if momentum.conserves_modes(&[r, s], &[p, q]) != allowed {
                        out.rule_disagreements += 1;
                    }
                    let class = if !allowed {
                        &mut out.forbidden
                    } else if raw == [0; 3] {
                        &mut out.straight
                    } else {
                        out.umklapp_large += u64::from(size > 1e-3);
                        &mut out.umklapp
                    };
                    class.0 += 1;
                    class.1 = class.1.max(size);
                    if allowed {
                        let same = new.re.to_bits() == old.re.to_bits()
                            && new.im.to_bits() == old.im.to_bits();
                        out.model_not_identical += u64::from(!same);
                    } else {
                        out.model_not_zero += u64::from(new != C64::new(0., 0.));
                    }
                }
            }
        }
    }
    out
}

fn report(tag: &str, census: &Census) {
    eprintln!(
        "{tag}: mesh {:?}, {} orbitals, {} elements. Momenta measured from the translation \
         eigenvalues (worst defect of the premise {:.2e}); the model's labels equal them: {}, \
         equal their negatives: {}. Forbidden by the rule: {} elements, largest in the full \
         transform {:.3e}. Allowed, raw sum zero: {} elements, largest {:.3e}. Allowed by an \
         umklapp (raw sum a nonzero multiple of N): {} elements, largest {:.3e}, {} above 1e-3 \
         (a rule without the wrap would drop them; the rule with the extents of the first two \
         axes exchanged would forbid {} elements above 1e-3). The rule of the pools against the \
         integer classification: {} disagreements. Model \
         against the full transform: {} allowed elements not bit-identical, {} forbidden \
         elements not zero.",
        census.mesh,
        census.n,
        census.n.pow(4),
        census.defect,
        census.labels_are_measured,
        census.labels_are_negated,
        census.forbidden.0,
        census.forbidden.1,
        census.straight.0,
        census.straight.1,
        census.umklapp.0,
        census.umklapp.1,
        census.umklapp_large,
        census.swapped_large,
        census.rule_disagreements,
        census.model_not_identical,
        census.model_not_zero,
    );
}

fn check(tag: &str, census: &Census) {
    report(tag, census);
    // The premise: every orbital is an eigenvector of each translation, with a root-of-unity
    // eigenvalue of the mesh.
    assert!(
        census.defect < 1e-6,
        "{tag}: premise defect {:e}",
        census.defect
    );
    // The labels are the measured momenta, or all of them the negatives (a global flip of
    // `k -> -k` that the rule cannot see).
    assert!(
        census.labels_are_measured || census.labels_are_negated,
        "{tag}: the labels are not the measured momenta"
    );
    // (a) what the rule forbids is the noise of the factorization.
    assert!(
        census.forbidden.1 < 1e-8,
        "{tag}: a forbidden element of {:e}",
        census.forbidden.1
    );
    // (b) the umklapp elements exist and are not small.
    assert!(census.umklapp.0 > 0, "{tag}: no umklapp quadruple");
    assert!(
        census.umklapp.1 > 1e-3 && census.umklapp.1 > 1e5 * census.forbidden.1,
        "{tag}: the umklapp elements are at {:e}",
        census.umklapp.1
    );
    // The integer classification is the rule of the pools, and (c) the selected build is the full
    // transform on every allowed element, umklapp ones included, and zero on every other one.
    assert_eq!(census.rule_disagreements, 0, "{tag}");
    assert_eq!(census.model_not_identical, 0, "{tag}");
    assert_eq!(census.model_not_zero, 0, "{tag}");
}

/// A chain of three cells (an odd mesh): the orbitals at `k = 1` and `2` pair into `1 + 2 = 3`,
/// the zone sum of the umklapp.
#[test]
fn an_odd_chain_has_large_umklapp_elements_and_no_forbidden_ones() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (integrals, rhf) = chain(&ctx, 3, PLAIN);
    check("chain, 3 cells", &census(&ctx, &integrals, &rhf));
}

/// A chain of four cells (an even mesh, with the self-conjugate zone-boundary orbital `k = 2`
/// and the degenerate pair `k = 1, 3`).
#[test]
fn an_even_chain_has_large_umklapp_elements_and_no_forbidden_ones() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (integrals, rhf) = chain(&ctx, 4, PLAIN);
    check("chain, 4 cells", &census(&ctx, &integrals, &rhf));
}

/// A `3 x 2 x 1` mesh of an oblique layer: a different extent per axis (odd and even), lattice
/// vectors at 120 degrees (the labels are in the reciprocal basis of the lattice, not Cartesian),
/// and an umklapp along either axis or both.
#[test]
fn an_oblique_layer_with_a_different_mesh_per_axis_obeys_the_rule_with_umklapp() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (integrals, rhf) = hexagonal_layer(&ctx, [3, 2, 1]);
    let found = census(&ctx, &integrals, &rhf);
    check("oblique layer, 3 x 2 x 1", &found);
    // Exchanging the extents of the two axes would forbid elements that are not small.
    assert!(found.swapped_large > 0);
}

/// The pool keeps exactly the generators whose net crystal momentum is zero: the support of each
/// generator is measured in the determinants of the sector (each nonzero element of its matrix
/// between two determinants, with the total momentum of each from the measured orbital momenta),
/// and compared with the labels the pruning reads. Chain of three cells, the umklapp mesh.
#[test]
fn the_pool_keeps_the_generators_that_conserve_the_measured_momentum_modulo_the_mesh() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (integrals, rhf) = chain(&ctx, 3, PLAIN);
    let (model, momentum) = rhf
        .bloch_model(&integrals, None, Representation::Dense)
        .unwrap();
    let c = model.bloch_orbitals.as_ref().unwrap();
    let n = c.ncols();
    let mesh = [3usize, 1, 1];
    let (measured, defect) = measured_momenta(&integrals, c);
    assert!(defect < 1e-6, "premise defect {defect:e}");
    // The same momenta on a mesh too large to wrap: conservation without the reciprocal vector.
    let unwrapped = CrystalMomentum::new([1 << 20; 3], measured.clone()).unwrap();
    let own = CrystalMomentum::new(mesh, measured).unwrap();
    let full = model
        .problem(&ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let pruned = full.with_momentum(&momentum).unwrap();
    let basis = full.register("the support of the pool").unwrap();
    let kets = basis.indices.as_slice();
    let d = kets.len();
    let modes = 2 * n;
    // The jordan_wigner ket of a determinant is its occupation (mode `j` at bit `modes - 1 - j`).
    assert_eq!(full.register_reference(), 0b111000_111000);
    assert!(kets.iter().all(|k| k.count_ones() == 6));

    let (mut conserving, mut violating, mut mixed, mut null) = (BTreeSet::new(), 0usize, 0usize, 0);
    let mut with_raw_umklapp = BTreeSet::new();
    for generator in &full.pool {
        let dense = generator.operator.dense(&ctx, basis).unwrap();
        let (mut zero_net, mut other_net, mut raw_nonzero) = (0u64, 0u64, false);
        for r in 0..d {
            for col in 0..d {
                if dense.as_slice()[r * d + col].norm() > 1e-12 {
                    let (a, b) = (own.total(modes, kets[r]), own.total(modes, kets[col]));
                    let net: [i64; 3] = std::array::from_fn(|x| a[x] - b[x]);
                    if (0..3).all(|x| net[x] % mesh[x] as i64 == 0) {
                        zero_net += 1;
                        raw_nonzero |= net != [0; 3];
                    } else {
                        other_net += 1;
                    }
                }
            }
        }
        match (zero_net > 0, other_net > 0) {
            (true, false) => {
                conserving.insert(generator.label.clone());
                if raw_nonzero {
                    with_raw_umklapp.insert(generator.label.clone());
                }
            }
            (false, true) => violating += 1,
            (true, true) => mixed += 1,
            (false, false) => null += 1,
        }
    }
    let kept: BTreeSet<String> = pruned.pool.iter().map(|g| g.label.clone()).collect();
    assert_eq!(kept.len(), pruned.pool.len(), "labels are not unique");
    let (dropped_allowed, kept_forbidden) = (
        conserving.difference(&kept).count(),
        kept.difference(&conserving).count(),
    );

    // The gradients of the whole pool on the state after one growth step.
    let first = SolveOptions {
        adapt: true,
        max_growth: 1,
        ..Default::default()
    };
    let state = full.solve(&first, None).unwrap().state;
    let gradients = full.pool_gradients(&state, true).unwrap();
    let live_umklapp = full
        .pool
        .iter()
        .zip(&gradients)
        .filter(|(g, &gradient)| with_raw_umklapp.contains(&g.label) && gradient.abs() > 1e-8)
        .count();
    let live_lost = full
        .pool
        .iter()
        .zip(&gradients)
        .filter(|(g, &gradient)| !kept.contains(&g.label) && gradient.abs() > 1e-8)
        .count();
    eprintln!(
        "pool of the 3-cell chain, {d} determinants in the sector: {} generators; by the measured \
         support: {} conserve the momentum modulo the mesh, {violating} do not, {mixed} are mixed, \
         {null} have no element; the labels keep {} of them; allowed generators dropped \
         {dropped_allowed}, forbidden generators kept {kept_forbidden}; kept generators whose \
         elements change the raw total by a multiple of 3 (umklapp): {}, of them with a gradient \
         above 1e-8 on the state of one growth step: {live_umklapp}; pruned generators with a \
         gradient: {live_lost}",
        full.pool.len(),
        conserving.len(),
        kept.len(),
        with_raw_umklapp.len(),
    );
    // ADAPT on the whole pool, on the pool the rule prunes, and on the pool a rule without the
    // reciprocal vector would keep.
    let strict = full.with_momentum(&unwrapped).unwrap();
    let adapt = SolveOptions {
        adapt: true,
        max_growth: 10,
        gradient_tolerance: Some(1e-5),
        ..Default::default()
    };
    let e_full = full.solve(&adapt, None).unwrap().energy;
    let e_pruned = pruned.solve(&adapt, None).unwrap().energy;
    let e_strict = strict.solve(&adapt, None).unwrap().energy;
    eprintln!(
        "ADAPT, 3-cell chain, 10 steps: whole pool ({} generators) {e_full:.10} Ha, pool of the \
         rule modulo the mesh ({}) {e_pruned:.10} Ha (difference {:.3e}), pool of a rule without \
         the wrap ({}) {e_strict:.10} Ha (difference to the whole pool {:.3e})",
        full.pool.len(),
        pruned.pool.len(),
        e_pruned - e_full,
        strict.pool.len(),
        e_strict - e_full,
    );
    assert!((e_pruned - e_full).abs() < 1e-8);
    assert_eq!(
        (mixed, null, dropped_allowed, kept_forbidden, live_lost),
        (0, 0, 0, 0, 0)
    );
    assert_eq!(conserving, kept);
    assert!(
        !with_raw_umklapp.is_empty(),
        "no generator of the pool is an umklapp one"
    );
}

/// A Hermitian `n x n` matrix of reproducible pseudo-random entries.
fn hermitian(n: usize, seed: u64) -> DMatrix<C64> {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let raw = DMatrix::from_fn(n, n, |_, _| C64::new(next(), next()));
    (&raw + raw.adjoint()) * C64::new(0.5, 0.)
}

/// The integer coordinates of the flat mesh point `point`.
fn coordinates(mesh: [usize; 3], point: usize) -> [i64; 3] {
    [
        (point / (mesh[1] * mesh[2])) as i64,
        ((point / mesh[2]) % mesh[1]) as i64,
        (point % mesh[2]) as i64,
    ]
}

/// The double-factorized split by momentum transfer and the selection of the build, on meshes
/// with umklapp (odd, even, different per axis, three axes): every quadruple is classified by
/// plain integer arithmetic, and `allows`, `targets`, the pairing of the transfers
/// (`transfer(p, r) == opposite(transfer(q, s))`) and the sum of the products of the parts agree
/// with it, the umklapp quadruples included.
#[test]
fn the_transfer_pairing_of_the_double_factorized_leaf_includes_the_umklapp_quadruples() {
    for mesh in [[3usize, 1, 1], [4, 1, 1], [3, 2, 1], [3, 3, 1], [2, 2, 2]] {
        let total = mesh.iter().product::<usize>();
        let points: Vec<usize> = (0..total).chain(0..total).collect();
        let blocks = MomentumBlocks::new(mesh, points.clone()).unwrap();
        let n = points.len();
        let leaf = hermitian(n, 5);
        let parts = momentum_pairings(Some(&blocks), 1., leaf.clone());
        let label = |orbital: usize| coordinates(mesh, points[orbital]);
        // The opposite of a point is its negative modulo the mesh.
        for point in 0..total {
            let k = coordinates(mesh, point);
            let minus = coordinates(mesh, blocks.opposite(point));
            assert!((0..3).all(|a| minus[a] == (-k[a]).rem_euclid(mesh[a] as i64)));
        }
        let (mut umklapp, mut allowed) = (0u64, 0u64);
        let (mut pairing_wrong, mut targets_wrong, mut rule_wrong) = (0u64, 0u64, 0u64);
        let (mut worst_umklapp, mut worst_forbidden) = (0f64, 0f64);
        let mut targets = Vec::new();
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    blocks.targets(p, q, r, &mut targets);
                    for s in 0..n {
                        let raw: [i64; 3] = std::array::from_fn(|a| {
                            label(p)[a] + label(q)[a] - label(r)[a] - label(s)[a]
                        });
                        let conserved = (0..3).all(|a| raw[a] % mesh[a] as i64 == 0);
                        let by_umklapp = conserved && raw != [0; 3];
                        allowed += u64::from(conserved);
                        umklapp += u64::from(by_umklapp);
                        rule_wrong += u64::from(blocks.allows(p, q, r, s) != conserved);
                        targets_wrong += u64::from(targets.contains(&s) != conserved);
                        pairing_wrong += u64::from(
                            (blocks.transfer(p, r) == blocks.opposite(blocks.transfer(q, s)))
                                != conserved,
                        );
                        let paired: C64 = parts
                            .iter()
                            .map(|part| part.matrix[(p, r)] * part.matrix[(q, s)])
                            .sum();
                        if conserved {
                            let miss = (paired - leaf[(p, r)] * leaf[(q, s)]).norm();
                            if by_umklapp {
                                worst_umklapp = worst_umklapp.max(miss);
                            }
                            assert!(miss < 1e-14, "{mesh:?} ({p},{q},{r},{s}): {miss:e}");
                        } else {
                            worst_forbidden = worst_forbidden.max(paired.norm());
                        }
                    }
                }
            }
        }
        eprintln!(
            "pairings, mesh {mesh:?}, {n} orbitals, {} parts: {allowed} allowed quadruples of {}, \
             {umklapp} of them by an umklapp; disagreements with the integer rule: allows \
             {rule_wrong}, targets {targets_wrong}, transfer pairing {pairing_wrong}; paired \
             products against the leaf's on the umklapp quadruples {worst_umklapp:.2e}; largest \
             product at a forbidden quadruple {worst_forbidden:.2e}",
            parts.len(),
            n.pow(4),
        );
        assert!(umklapp > 0, "{mesh:?} has no umklapp quadruple");
        assert_eq!((rule_wrong, targets_wrong, pairing_wrong), (0, 0, 0));
        assert!(worst_forbidden < 1e-14);
    }
}

/// A label is a class modulo the mesh: the unsigned representatives of `0..N`, the signed ones
/// (`-N/2 < k <= N/2`) and any other integer representative give the same rule.
#[test]
fn the_rule_does_not_depend_on_the_representative_of_a_label() {
    for mesh in [[3usize, 1, 1], [4, 1, 1], [3, 2, 1], [3, 3, 1], [2, 2, 2]] {
        let total = mesh.iter().product::<usize>();
        let unsigned: Vec<[i64; 3]> = (0..total)
            .chain(0..total)
            .map(|point| coordinates(mesh, point))
            .collect();
        let signed: Vec<[i64; 3]> = unsigned
            .iter()
            .map(|k| {
                std::array::from_fn(|a| {
                    let extent = mesh[a] as i64;
                    if 2 * k[a] > extent {
                        k[a] - extent
                    } else {
                        k[a]
                    }
                })
            })
            .collect();
        let scrambled: Vec<[i64; 3]> = unsigned
            .iter()
            .enumerate()
            .map(|(orbital, k)| {
                std::array::from_fn(|a| k[a] + mesh[a] as i64 * (orbital as i64 % 5 - 2 + a as i64))
            })
            .collect();
        let rule = CrystalMomentum::new(mesh, unsigned).unwrap();
        let others = [
            CrystalMomentum::new(mesh, signed).unwrap(),
            CrystalMomentum::new(mesh, scrambled).unwrap(),
        ];
        let n = rule.orbital_k.len();
        let mut differ = 0u64;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let reference = rule.conserves_modes(&[r, s], &[p, q]);
                        for other in &others {
                            differ +=
                                u64::from(other.conserves_modes(&[r, s], &[p, q]) != reference);
                        }
                    }
                }
            }
        }
        eprintln!(
            "representatives of the labels, mesh {mesh:?}, {n} orbitals: {differ} quadruples \
             where the signed or the scrambled labels disagree with the unsigned ones"
        );
        assert_eq!(differ, 0, "{mesh:?}");
    }
}
