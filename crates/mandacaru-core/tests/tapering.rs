//! MG-Q7: Z2 tapering (`quantum::tapering`) on H2, LiH and H2O under every mapping, with the
//! Hamiltonians built here from their real-space integrals (HAO basis, a frozen core and an
//! active space for LiH and water): the generators found commute with the Hamiltonian, the
//! tapered Hamiltonian is narrower by exactly their number, the reference determinant has the
//! same energy on both registers, and the tapered register's lowest eigenvalue equals the
//! untapered one (the reference's sector holds the ground state) where the untapered register
//! is small enough to diagonalize.
use mandacaru_core::{
    math::SpatialGrid,
    molecular::{MolecularIntegrals, ScfOptions},
    quantum::{
        algebra::{Basis, Operator},
        tapering::Taper,
        Encoding, C64,
    },
    Context, Geometry, LengthUnit,
};

/// `(hamiltonian, encoding)` of a molecule under `mapping`: H2 at 0.74 Angstrom (2 orbitals),
/// LiH at 1.595 Angstrom (frozen 1s core, the bond orbital pair active) and water (frozen
/// oxygen 1s, 6 active orbitals, 4 + 4 electrons), each centered on the grid so the point-group
/// symmetry is exact on it.
fn molecule(ctx: &Context, name: &str, mapping: &str) -> (Operator, Encoding) {
    let centre = 4.2;
    let (numbers, positions, electrons, frozen, active): (
        Vec<u8>,
        Vec<[f64; 3]>,
        usize,
        Vec<usize>,
        Vec<usize>,
    ) = match name {
        "H2" => (
            vec![1, 1],
            vec![
                [centre, centre, centre - 0.37],
                [centre, centre, centre + 0.37],
            ],
            1,
            vec![],
            vec![],
        ),
        "LiH" => (
            vec![3, 1],
            vec![
                [centre, centre, centre - 0.7975],
                [centre, centre, centre + 0.7975],
            ],
            2,
            vec![0],
            vec![1, 2],
        ),
        _ => (
            vec![8, 1, 1],
            vec![
                [centre, centre, centre],
                [centre - 0.7569, centre, centre + 0.5859],
                [centre + 0.7569, centre, centre + 0.5859],
            ],
            5,
            vec![0],
            (1..7).collect(),
        ),
    };
    let geometry = Geometry::new(
        numbers,
        positions,
        [[8.4, 0., 0.], [0., 8.4, 0.], [0., 0., 8.4]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.35 / 0.529177210903; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        r#"{"name":"HAO"}"#,
        "spectral",
        None,
        Default::default(),
    )
    .unwrap();
    let reference = integrals
        .mean_field(
            "rhf",
            [electrons, electrons],
            &ScfOptions {
                tolerance: 1e-12,
                ..Default::default()
            },
        )
        .unwrap();
    let model = reference.model(&integrals).unwrap();
    let (m, particles, operator) = if frozen.is_empty() {
        (
            model.m,
            model.particles,
            model.operator(ctx, mapping).unwrap(),
        )
    } else {
        let reduced = model.reduce(ctx, &frozen, &active).unwrap();
        (
            reduced.m,
            reduced.particles,
            reduced.operator(ctx, mapping).unwrap(),
        )
    };
    (operator, Encoding::new(mapping, 2 * m, particles).unwrap())
}

fn label(n: usize, mask: u64) -> String {
    (0..n)
        .map(|j| {
            if mask & (1 << (n - 1 - j)) != 0 {
                'Z'
            } else {
                'I'
            }
        })
        .collect()
}

fn lowest(ctx: &Context, operator: &Operator) -> f64 {
    let n = operator.n;
    let basis = Basis::register(ctx, n).unwrap();
    let dense = operator.dense(ctx, &basis).unwrap();
    let size = 1 << n;
    let matrix = nalgebra::DMatrix::from_fn(size, size, |i, j| dense.as_slice()[i * size + j]);
    matrix
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .fold(f64::INFINITY, |m, &e| m.min(e))
}

/// The expectation of an operator on the computational state `bits`: only its Z-type terms
/// contribute.
fn diagonal(operator: &Operator, bits: u64) -> f64 {
    let n = operator.n;
    operator
        .labels()
        .iter()
        .filter(|(l, _)| l.chars().all(|c| c == 'I' || c == 'Z'))
        .map(|(l, c)| {
            let odd = l
                .chars()
                .enumerate()
                .filter(|&(j, ch)| ch == 'Z' && bits & (1 << (n - 1 - j)) != 0)
                .count()
                % 2;
            c.re * if odd == 0 { 1. } else { -1. }
        })
        .sum()
}

#[test]
fn the_tapered_hamiltonians_keep_the_spectrum_of_their_sector() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for (name, mapping) in [
        ("H2", "jordan_wigner"),
        ("H2", "parity"),
        ("H2", "parity_reduced"),
        ("H2", "bravyi_kitaev"),
        ("LiH", "jordan_wigner"),
        ("LiH", "parity_reduced"),
        ("LiH", "bravyi_kitaev"),
        ("H2O", "jordan_wigner"),
    ] {
        let case = format!("{name} {mapping}");
        let (h, encoding) = molecule(&ctx, name, mapping);
        let n = h.n;
        let reference = encoding.reference();
        let Some(taper) = Taper::find(&h, reference) else {
            // A two-qubit parity-reduced register has no symmetry left to remove.
            assert!(
                mapping == "parity_reduced" && n <= 2,
                "{case}: no Z2 symmetry beyond the identity"
            );
            println!("{case}: {n} qubits, nothing to taper");
            continue;
        };
        // Every generator commutes with the Hamiltonian: an even number of X or Y factors sit
        // where it has a Z.
        for &mask in &taper.found {
            let z = label(n, mask);
            for (l, _) in h.labels() {
                let anticommuting = l
                    .chars()
                    .zip(z.chars())
                    .filter(|&(p, s)| s == 'Z' && (p == 'X' || p == 'Y'))
                    .count();
                assert_eq!(anticommuting % 2, 0, "{case}: {z} against {l}");
            }
        }
        let tapered = taper.operator(&ctx, &h).unwrap();
        assert_eq!(tapered.n, n - taper.found.len(), "{case}: width");
        assert_eq!(tapered.n, taper.width(), "{case}: width");
        // The reference determinant is in the sector: both registers give its energy.
        let a = diagonal(&h, reference);
        let b = diagonal(&tapered, taper.bits(reference));
        println!(
            "{case}: {n} -> {} qubits, reference energy {a:+.12} / {b:+.12}",
            tapered.n
        );
        assert!((a - b).abs() <= 1e-10, "{case}: {a} against {b}");
        if n <= 4 {
            let full = lowest(&ctx, &h);
            let e = lowest(&ctx, &tapered);
            println!("{case}: lowest {e:+.12} (untapered {full:+.12})");
            assert!((e - full).abs() <= 1e-10, "{case}: {e} against {full}");
        }
    }
}

#[test]
fn a_leaking_operator_is_refused_and_an_observable_is_projected() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let one = C64::new(1., 0.);
    // ZZ is a symmetry of XX + ZZ; XI anticommutes with it.
    let h = Operator::new(&ctx, 2, &[("XX".into(), one), ("ZZ".into(), one)]).unwrap();
    let taper = Taper::find(&h, 0).unwrap();
    assert_eq!(taper.width(), 1);
    let leaking = Operator::new(&ctx, 2, &[("XI".into(), one), ("ZZ".into(), one)]).unwrap();
    assert!(taper
        .operator(&ctx, &leaking)
        .unwrap_err()
        .to_string()
        .contains("does not commute"));
    let projected = taper.observable(&ctx, &leaking).unwrap();
    assert_eq!(projected.labels().len(), 1);
    // No symmetry: nothing to taper.
    let x = Operator::new(&ctx, 1, &[("X".into(), one), ("Z".into(), one)]).unwrap();
    assert!(Taper::find(&x, 0).is_none());
}
