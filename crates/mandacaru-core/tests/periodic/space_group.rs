use mandacaru_periodic::{space_group::find, space_group::Cell};
use nalgebra::Matrix3;

#[test]
fn test_si_diamond_primitive() {
    let a = 5.43;
    let fcc = 0.5 * a * Matrix3::new(0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0);
    let frac = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]];
    let labels = [14, 14];
    let cell = Cell {
        lattice: fcc,
        fractional: &frac,
        labels: &labels,
    };

    let ops = find(&cell, 1e-5).unwrap();
    assert_eq!(ops.rotations.len(), 48);
    assert_eq!(ops.n_distinct_rotations, 48);
    assert_eq!(ops.n_pure_translations, 1);
    assert_eq!(ops.point_group.symbol, "m-3m");

    // Atom map check
    let mut map = vec![0; 2];
    for i in 0..ops.len() {
        ops.atom_map(i, &mut map);
        assert_eq!(map.len(), 2);
        assert!(map[0] < 2 && map[1] < 2 && map[0] != map[1]);
    }
}

#[test]
fn test_cu_fcc_primitive() {
    let a = 3.61;
    let fcc: Matrix3<f64> = 0.5 * a * Matrix3::new(0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0);
    let frac = [[0.0, 0.0, 0.0]];
    let labels = [29];
    let cell = Cell {
        lattice: fcc,
        fractional: &frac,
        labels: &labels,
    };

    let ops = find(&cell, 1e-5).unwrap();
    assert_eq!(ops.rotations.len(), 48);
    assert_eq!(ops.n_distinct_rotations, 48);
    assert_eq!(ops.n_pure_translations, 1);
    assert_eq!(ops.point_group.symbol, "m-3m");
}

#[test]
fn test_mg_hcp() {
    let a = 3.21;
    let c = 5.21;
    let hex = Matrix3::new(
        a,
        0.0,
        0.0,
        -a / 2.0,
        a * 3.0f64.sqrt() / 2.0,
        0.0,
        0.0,
        0.0,
        c,
    );
    let frac = [[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]];
    let labels = [12, 12];
    let cell = Cell {
        lattice: hex,
        fractional: &frac,
        labels: &labels,
    };

    let ops = find(&cell, 1e-5).unwrap();
    assert_eq!(ops.rotations.len(), 24);
    assert_eq!(ops.point_group.symbol, "6/mmm");
}

#[test]
fn test_aln_wurtzite() {
    let a = 3.11;
    let c = 4.98;
    let u = 0.382;
    let hex = Matrix3::new(
        a,
        0.0,
        0.0,
        -a / 2.0,
        a * 3.0f64.sqrt() / 2.0,
        0.0,
        0.0,
        0.0,
        c,
    );
    let frac = [
        [1.0 / 3.0, 2.0 / 3.0, 0.0],
        [2.0 / 3.0, 1.0 / 3.0, 0.5],
        [1.0 / 3.0, 2.0 / 3.0, u],
        [2.0 / 3.0, 1.0 / 3.0, 0.5 + u],
    ];
    let labels = [13, 13, 7, 7]; // Al, Al, N, N
    let cell = Cell {
        lattice: hex,
        fractional: &frac,
        labels: &labels,
    };

    let ops = find(&cell, 1e-5).unwrap();
    assert_eq!(ops.rotations.len(), 12);
    assert_eq!(ops.point_group.symbol, "6mm");
}

#[test]
fn test_mgo_rocksalt() {
    let a = 4.2;
    let fcc = 0.5 * a * Matrix3::new(0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0);
    let frac = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]];
    let labels = [12, 8]; // Mg, O
    let cell = Cell {
        lattice: fcc,
        fractional: &frac,
        labels: &labels,
    };

    let ops = find(&cell, 1e-5).unwrap();
    assert_eq!(ops.rotations.len(), 48);
    assert_eq!(ops.point_group.symbol, "m-3m");
}

#[test]
fn test_slab_3d_group() {
    // 2-D square hydrogen layer with vacuum in z
    let a = 2.5;
    let vac = 12.0;
    let lat = Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, vac);
    let frac = [[0.0, 0.0, 0.0]];
    let labels = [1];
    let cell = Cell {
        lattice: lat,
        fractional: &frac,
        labels: &labels,
    };

    let ops = find(&cell, 1e-5).unwrap();
    assert_eq!(ops.rotations.len(), 16);
    assert_eq!(ops.point_group.symbol, "4/mmm");
}

#[test]
fn test_boundary_atoms() {
    // Atoms at boundary near 0 and 1
    let a = 3.61;
    let sc = Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a);
    let frac = [
        [1.0 - 1e-12, 1e-13, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5 - 1e-12, 1.0 - 1e-13],
    ];
    let labels = [29, 29, 29, 29];
    let cell = Cell {
        lattice: sc,
        fractional: &frac,
        labels: &labels,
    };

    let ops = find(&cell, 1e-5).unwrap();
    assert_eq!(ops.rotations.len(), 192);
}

#[test]
fn test_cu_supercells() {
    let a = 3.61;
    let fcc: Matrix3<f64> = 0.5 * a * Matrix3::new(0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0);
    // 2x1x1 supercell of primitive Cu: cell has double volume, 2 atoms
    let lat = Matrix3::new(
        2.0 * fcc[(0, 0)],
        2.0 * fcc[(0, 1)],
        2.0 * fcc[(0, 2)],
        fcc[(1, 0)],
        fcc[(1, 1)],
        fcc[(1, 2)],
        fcc[(2, 0)],
        fcc[(2, 1)],
        fcc[(2, 2)],
    );
    let frac = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
    let labels = [29, 29];
    let cell = Cell {
        lattice: lat,
        fractional: &frac,
        labels: &labels,
    };

    let ops = find(&cell, 1e-5).unwrap();
    // In this non-cubic 2x1x1 representation of FCC, metric symmetry gives 12 rotations x 2 pure = 24 ops
    assert_eq!(ops.rotations.len(), 24);
    assert_eq!(ops.n_distinct_rotations, 12);
    assert_eq!(ops.n_pure_translations, 2);

    // 2x2x2 supercell of primitive FCC: 8 atoms, 48 point group ops * 8 pure translations = 384 ops
    let lat_222 = 2.0 * fcc;
    let mut frac_222 = Vec::new();
    let mut labels_222 = Vec::new();
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                frac_222.push([0.5 * i as f64, 0.5 * j as f64, 0.5 * k as f64]);
                labels_222.push(29);
            }
        }
    }
    let cell_222 = Cell {
        lattice: lat_222,
        fractional: &frac_222,
        labels: &labels_222,
    };
    let ops_222 = find(&cell_222, 1e-5).unwrap();
    assert_eq!(ops_222.rotations.len(), 384);
    assert_eq!(ops_222.n_distinct_rotations, 48);
    assert_eq!(ops_222.n_pure_translations, 8);
}

#[test]
fn test_error_handling() {
    let a = 3.0;
    let lat = Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a);

    // Zero atoms
    let empty_cell = Cell {
        lattice: lat,
        fractional: &[],
        labels: &[],
    };
    assert!(find(&empty_cell, 1e-5).is_err());

    // Atoms too close
    let close_frac = [[0.0, 0.0, 0.0], [1e-7, 0.0, 0.0]];
    let close_labels = [1, 1];
    let close_cell = Cell {
        lattice: lat,
        fractional: &close_frac,
        labels: &close_labels,
    };
    let err = find(&close_cell, 1e-5).unwrap_err();
    assert!(err.to_string().contains("too close distance between atoms"));
}

#[test]
fn test_million_length_axis_sparse_grid() {
    use mandacaru_periodic::space_group::search::SparseGrid;
    let lat = Matrix3::new(2.5, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 1e6);
    let frac = [[0.0, 0.0, 0.0]];
    let labels = [1];
    let grid = SparseGrid::new(&frac, &lat, 1e-5).unwrap();
    let matched = grid.find_match(&[0.0, 0.0, 0.0], 1, &frac, &labels, &lat, 1e-5);
    assert_eq!(matched, Some(0));
}

#[test]
fn test_detect_respects_budget() {
    use mandacaru_math::{Context, Error};
    use mandacaru_periodic::space_group::{detect, Magnetism, Structure, Tolerances};

    let rows = [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 12.0]];
    let frac = [[0.0, 0.0, 0.0]];
    let species = [1];
    let structure = Structure::from_rows(rows, &frac, &species);

    // Tiny 64-byte budget must return Error::Budget
    let ctx_tiny = Context::new(Some(1), 64).unwrap();
    let err = detect(&ctx_tiny, &structure, &Magnetism::None, Tolerances::DEFAULT).unwrap_err();
    match err {
        Error::Budget { .. } => {}
        other => panic!("expected Error::Budget, got {:?}", other),
    }

    // Sufficient budget succeeds
    let ctx_ok = Context::new(Some(1), 10_000_000).unwrap();
    let detection = detect(&ctx_ok, &structure, &Magnetism::None, Tolerances::DEFAULT).unwrap();
    assert_eq!(detection.operations.rotations.len(), 16);
}

/// A collinear or axial detection reads one moment per atom. An empty list (which would index
/// past the end of the moment classes), a short one and a long one are refused by name, before
/// the search, and the matching list is accepted.
#[test]
fn detect_refuses_a_moment_list_that_does_not_match_the_atoms() {
    use mandacaru_math::{Context, Error};
    use mandacaru_periodic::space_group::{detect, Magnetism, Structure, Tolerances};

    let rows = [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 12.0]];
    let frac = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]];
    let species = [1, 1];
    let structure = Structure::from_rows(rows, &frac, &species);
    let ctx = Context::new(Some(1), 10_000_000).unwrap();
    for (magnetism, given, kind) in [
        (Magnetism::Collinear(vec![]), 0, "collinear"),
        (Magnetism::Collinear(vec![1.]), 1, "collinear"),
        (Magnetism::Axial(vec![]), 0, "axial"),
        (Magnetism::Axial(vec![[0., 0., 1.]; 3]), 3, "axial"),
    ] {
        let message = match detect(&ctx, &structure, &magnetism, Tolerances::DEFAULT) {
            Err(Error::Invalid(message)) => message,
            other => panic!("{kind} with {given} moments: expected a refusal, got {other:?}"),
        };
        assert_eq!(
            message,
            format!("{given} moments were given for 2 atoms: a {kind} detection needs one moment per atom")
        );
    }
    let kept = detect(
        &ctx,
        &structure,
        &Magnetism::Collinear(vec![1., -1.]),
        Tolerances::DEFAULT,
    )
    .unwrap();
    assert!(kept.counts().0 >= 1);
}

/// A collinear detection keeps the operations that map each atom onto an atom of its moment; with
/// the spin flips asked for it also keeps those that map it onto the opposite moment, flagged. A
/// ferromagnet and a moment-free list keep no flip, and the two detections then agree.
#[test]
fn a_collinear_detection_keeps_the_spin_flips_only_when_asked() {
    use mandacaru_math::Context;
    use mandacaru_periodic::space_group::{detect, Magnetism, Structure, Tolerances};

    let rows = [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 12.0]];
    let frac = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]];
    let species = [1, 1];
    let structure = Structure::from_rows(rows, &frac, &species);
    let ctx = Context::new(Some(1), 10_000_000).unwrap();
    let run = |magnetism: Magnetism| detect(&ctx, &structure, &magnetism, Tolerances::DEFAULT);

    let moments = vec![1., -1.];
    let plain = run(Magnetism::Collinear(moments.clone())).unwrap();
    let flipping = run(Magnetism::Collinear(moments.clone()).with_spin_flips()).unwrap();
    assert!(Magnetism::Collinear(moments).with_spin_flips().flips_spin());
    // Every kept operation of the plain detection is kept, unflipped, by the flipping one.
    for (s, anti) in plain.kept() {
        assert!(!anti && !plain.flips[s]);
        assert!(flipping.kept().any(|(t, _)| t == s) && !flipping.flips[s]);
    }
    assert_eq!(plain.flipped_count(), 0);
    assert_eq!(flipping.flipped_count(), plain.counts().0);
    assert_eq!(flipping.counts().0, 2 * plain.counts().0);
    assert_eq!(flipping.magnetism.name(), "collinear");
    // Setting the flips aside gives the detection that was never asked for them, whole: the
    // setup keeps the flips only where they pay and falls back to this one.
    let stripped = flipping.clone().without_flips();
    assert_eq!(stripped.filter, plain.filter);
    assert_eq!(stripped.flips, plain.flips);
    assert_eq!(stripped.flipped_count(), 0);
    assert_eq!(stripped.counts(), plain.counts());

    // Moments of one sign (or the same within the tolerance): nothing exchanges the channels.
    for moments in [vec![1., 1.], vec![1., 1.00005], vec![1., 0.]] {
        let plain = run(Magnetism::Collinear(moments.clone())).unwrap();
        let flipping = run(Magnetism::Collinear(moments).with_spin_flips()).unwrap();
        assert_eq!(flipping.flipped_count(), 0);
        assert_eq!(flipping.counts(), plain.counts());
        assert_eq!(flipping.flips, vec![false; flipping.flips.len()]);
    }
    // A moment within the tolerance of its opposite is one class: the two atoms exchange.
    let nearly = run(Magnetism::Collinear(vec![1., -1.00005]).with_spin_flips()).unwrap();
    assert_eq!(nearly.counts(), flipping.counts());
    // A spinor moment keeps its anti-unitary operations and no flip.
    let axial = run(Magnetism::Axial(vec![[0., 0., 1.], [0., 0., -1.]]).with_spin_flips()).unwrap();
    assert_eq!(axial.flipped_count(), 0);
}

/// Type-II NiO in its four-atom rhombohedral cell (the cell of `test_magnetic_symmetry.py`): the
/// moments keep 12 of the 24 operations of the species, and the exchange of the spin channels
/// keeps all 24 (the detection's count; the grid may carry fewer, which the setup then drops).
#[test]
fn type_ii_nickel_oxide_has_24_operations_with_the_spin_flips_and_12_without() {
    use mandacaru_math::Context;
    use mandacaru_periodic::space_group::{detect, Magnetism, Structure, Tolerances};

    let a = 4.17 * 1.889_726_124_565_062;
    let rows = [
        [a, a / 2., a / 2.],
        [a / 2., a, a / 2.],
        [a / 2., a / 2., a],
    ];
    let positions = [
        [0., 0., 0.],
        [0., a / 2., a / 2.],
        [a / 2., 0., 0.],
        [a / 2., a / 2., a / 2.],
    ];
    let structure = Structure::from_positions(rows, &positions, &[28, 28, 8, 8]).unwrap();
    let ctx = Context::new(Some(1), 100_000_000).unwrap();
    let moments = vec![2., -2., 0., 0.];
    let species = detect(&ctx, &structure, &Magnetism::None, Tolerances::DEFAULT).unwrap();
    let plain = detect(
        &ctx,
        &structure,
        &Magnetism::Collinear(moments.clone()),
        Tolerances::DEFAULT,
    )
    .unwrap();
    let flipping = detect(
        &ctx,
        &structure,
        &Magnetism::Collinear(moments).with_spin_flips(),
        Tolerances::DEFAULT,
    )
    .unwrap();
    println!(
        "NiO type II: {} operations of the species, {} keep the moments, {} with the flips ({} \
         exchanging the channels)",
        species.counts().0,
        plain.counts().0,
        flipping.counts().0,
        flipping.flipped_count()
    );
    assert_eq!(species.counts().0, 24);
    assert_eq!(plain.counts().0, 12);
    assert_eq!(flipping.counts().0, 24);
    assert_eq!(flipping.flipped_count(), 12);

    // The setup keeps the 24 only where the flips list fewer points of the mesh than the 12 do
    // (`detect_used`, the rule the views and the setup share): a doubled cell's flip is a
    // translation, whose rotation the 12 already have.
    use mandacaru_periodic::kpath::{detect_used, irreducible_zone, SpinFlipRequest};
    let (size, gamma) = ([2, 2, 2], true);
    let with = irreducible_zone(&ctx, &flipping, size, gamma)
        .unwrap()
        .mesh
        .points
        .len();
    let without = irreducible_zone(&ctx, &plain, size, gamma)
        .unwrap()
        .mesh
        .points
        .len();
    let request = |hubbard, used| SpinFlipRequest {
        functional: "lda",
        hubbard,
        mesh: Some((size, gamma)),
        used,
    };
    let moments = Magnetism::Collinear(vec![2., -2., 0., 0.]);
    let tolerances = Tolerances::DEFAULT;
    let kept = |request: &SpinFlipRequest| {
        detect_used(&ctx, &structure, moments.clone(), tolerances, request)
            .unwrap()
            .counts()
            .0
    };
    println!("NiO type II on the 2x2x2 mesh: {with} points with the flips, {without} without");
    assert_eq!(
        kept(&request(false, None)),
        if with < without { 24 } else { 12 }
    );
    // DFT+U cannot average with the exchange; a crystal's own answer replaces the rule.
    assert_eq!(kept(&request(true, None)), 12);
    assert_eq!(kept(&request(false, Some(true))), 24);
    assert_eq!(kept(&request(false, Some(false))), 12);
}

/// The rule the setup and the views share for the operations that exchange the spin channels, on
/// four H atoms of a plaquette (up on `+-x`, down on `+-y`: the swap is a quarter turn, a rotation
/// the 8 operations that keep the moments do not have, so it reduces the 3 x 3 x 3 mesh): the 16
/// operations are kept for a plain model, the 8 for DFT+U, a meta-GGA, an rVV10 correlation and a
/// hybrid, which cannot average with the exchange, and for a run with no mesh to reduce; a
/// crystal's own answer replaces the rule.
#[test]
fn the_views_keep_the_swap_of_a_plaquette_for_a_plain_model_only() {
    use mandacaru_math::Context;
    use mandacaru_periodic::kpath::{detect_used, SpinFlipRequest};
    use mandacaru_periodic::space_group::{Magnetism, Structure, Tolerances};

    let side = 7.;
    let rows = [[side, 0., 0.], [0., side, 0.], [0., 0., side]];
    let u = 1.75;
    let positions = [[u, 0., 0.], [-u, 0., 0.], [0., u, 0.], [0., -u, 0.]];
    let structure = Structure::from_positions(rows, &positions, &[1; 4]).unwrap();
    let ctx = Context::new(Some(1), 100_000_000).unwrap();
    let moments = Magnetism::Collinear(vec![0.8, 0.8, -0.8, -0.8]);
    let kept = |functional: &str, hubbard, mesh, used| {
        let request = SpinFlipRequest {
            functional,
            hubbard,
            mesh,
            used,
        };
        detect_used(
            &ctx,
            &structure,
            moments.clone(),
            Tolerances::DEFAULT,
            &request,
        )
        .unwrap()
        .counts()
        .0
    };
    let mesh = Some(([3, 3, 3], true));
    assert_eq!(kept("lda", false, mesh, None), 16);
    assert_eq!(kept("pbe", false, mesh, None), 16);
    for (what, count) in [
        ("DFT+U", kept("lda", true, mesh, None)),
        ("meta-GGA", kept("r2scan", false, mesh, None)),
        ("rVV10", kept("pbe+rvv10", false, mesh, None)),
        ("hybrid", kept("hse06", false, mesh, None)),
        ("no mesh", kept("lda", false, None, None)),
    ] {
        assert_eq!(count, 8, "{what}");
    }
    assert_eq!(kept("lda", false, None, Some(true)), 16);
    assert_eq!(kept("lda", false, mesh, Some(false)), 8);
}

/// Hexagonal hcp Mg is `P6_3/mmc` (No. 194, 24 operations) however it enters: the log's report
/// and the setup's operations read one structure. A cubic cell cannot show a lattice read as
/// columns where rows are meant (its matrix is symmetric); a hexagonal one gets the wrong metric.
#[test]
fn a_hexagonal_structure_gets_the_same_group_whether_it_enters_through_the_log_or_the_setup() {
    use crate::setup_symmetry_support::{logged, magnesium};
    let cell = magnesium(6);
    let fields = logged(&cell);
    assert!(
        fields["space_group"].contains("No. 194") && fields["space_group"].contains("P6_3/mmc"),
        "the log reports {:?}",
        fields["space_group"]
    );
    assert!(
        fields["space_group_operations"].starts_with("24 ("),
        "the log counts {:?}",
        fields["space_group_operations"]
    );
    assert_eq!(cell.symmetry().len(), 24, "the setup keeps 24 operations");
}

/// The group of a structure is a property of the crystal, not of how it is written down: a rigid
/// rotation of lattice and atoms, a shift of the origin, another order of the atoms and another
/// choice of primitive cell vectors (a unimodular change of basis) all describe one crystal.
mod invariance {
    use mandacaru_math::Context;
    use mandacaru_periodic::space_group::{detect, Magnetism, Structure, Tolerances};
    use nalgebra::{Matrix3, Rotation3, Unit, Vector3};

    /// A rotation matrix of the point operation and the fractional translation that goes with it.
    type Generator = ([[i32; 3]; 3], [f64; 3]);

    /// The positions `generators` carry `start` to (the general position of a group when `start`
    /// is generic), fractional, in `[0, 1)`.
    fn orbit(generators: &[Generator], start: [f64; 3]) -> Vec<[f64; 3]> {
        let mut points = vec![start];
        let mut next = 0;
        while next < points.len() {
            let p = points[next];
            next += 1;
            for (w, t) in generators {
                let q: [f64; 3] = std::array::from_fn(|i| {
                    let v = (0..3).map(|j| f64::from(w[i][j]) * p[j]).sum::<f64>() + t[i];
                    v - v.floor()
                });
                let known = points.iter().any(|r| {
                    r.iter().zip(&q).all(|(a, b)| {
                        let d = a - b;
                        (d - d.round()).abs() < 1e-9
                    })
                });
                if !known {
                    points.push(q);
                }
            }
            assert!(points.len() <= 192, "the generators do not close");
        }
        points
    }

    const INVERSION: [[i32; 3]; 3] = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];

    /// A crystal as a test builds it: lattice vectors as the columns of `columns` (bohr),
    /// fractional positions, species and, for a magnetic crystal, one collinear moment per atom
    /// and the direction `axis` an axial moment of the same pattern points along.
    #[derive(Clone)]
    struct Crystal {
        columns: Matrix3<f64>,
        fractional: Vec<[f64; 3]>,
        species: Vec<u32>,
        moments: Vec<f64>,
        axis: Vector3<f64>,
    }

    fn same_site(columns: &Matrix3<f64>, a: &Vector3<f64>, b: &Vector3<f64>) -> bool {
        let f = columns.try_inverse().expect("a lattice") * (a - b);
        f.iter().all(|x| (x - x.round()).abs() < 1e-9)
    }

    /// A seeded permutation of `0..n` (Fisher-Yates over splitmix64), never the identity.
    fn shuffled(n: usize, seed: u64) -> Vec<usize> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut uniform = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = ((uniform() * (i + 1) as f64) as usize).min(i);
            order.swap(i, j);
        }
        if n > 1 && order.iter().enumerate().all(|(i, &j)| i == j) {
            order.rotate_left(1);
        }
        order
    }

    impl Crystal {
        /// `atoms`: one `(species, positions)` per kind of atom.
        fn new(columns: Matrix3<f64>, atoms: &[(u32, Vec<[f64; 3]>)]) -> Self {
            let mut fractional = vec![];
            let mut species = vec![];
            for (z, positions) in atoms {
                for p in positions {
                    fractional.push(*p);
                    species.push(*z);
                }
            }
            Self {
                columns,
                fractional,
                species,
                moments: vec![],
                axis: Vector3::z(),
            }
        }

        fn cartesian(&self) -> Vec<Vector3<f64>> {
            self.fractional
                .iter()
                .map(|f| self.columns * Vector3::from(*f))
                .collect()
        }

        /// Lattice and atoms turned rigidly by `q`; the moments' axis turns with them.
        fn rotated(&self, q: &Matrix3<f64>) -> Self {
            let out = Self {
                columns: q * self.columns,
                axis: q * self.axis,
                ..self.clone()
            };
            for (before, after) in self.cartesian().iter().zip(out.cartesian()) {
                assert!(
                    (q * before - after).norm() < 1e-9,
                    "the rotation moved an atom"
                );
            }
            out
        }

        /// Every atom moved by `t` (fractional), a shift of the origin that is no lattice vector.
        fn shifted(&self, t: [f64; 3]) -> Self {
            let fractional = self
                .fractional
                .iter()
                .map(|f| {
                    std::array::from_fn(|i| {
                        let v = f[i] + t[i];
                        v - v.floor()
                    })
                })
                .collect();
            let out = Self {
                fractional,
                ..self.clone()
            };
            let by = self.columns * Vector3::from(t);
            for (before, after) in self.cartesian().iter().zip(out.cartesian()) {
                assert!(
                    same_site(&self.columns, &after, &(before + by)),
                    "the shift moved an atom by something else than the shift"
                );
            }
            out
        }

        /// The atoms listed in the order `order[0], order[1], ...`, species and moments with them.
        fn permuted(&self, order: &[usize]) -> Self {
            let pick = |i: usize| order[i];
            let out = Self {
                fractional: (0..order.len()).map(|i| self.fractional[pick(i)]).collect(),
                species: (0..order.len()).map(|i| self.species[pick(i)]).collect(),
                moments: if self.moments.is_empty() {
                    vec![]
                } else {
                    (0..order.len()).map(|i| self.moments[pick(i)]).collect()
                },
                ..self.clone()
            };
            let before = self.cartesian();
            for (i, after) in out.cartesian().iter().enumerate() {
                assert!(
                    (before[pick(i)] - after).norm() < 1e-12,
                    "the permutation moved an atom"
                );
            }
            out
        }

        /// The same lattice and atoms with the lattice vectors `a'_j = sum_i a_i m_ij`: a
        /// unimodular `m` (determinant 1) makes them the vectors of another primitive cell.
        fn rebased(&self, m: &Matrix3<i32>) -> Self {
            let m = m.map(f64::from);
            assert_eq!(
                m.determinant().round(),
                1.,
                "a change of primitive cell is unimodular"
            );
            let columns = self.columns * m;
            let inverse = m.try_inverse().expect("unimodular");
            let fractional = self
                .fractional
                .iter()
                .map(|f| {
                    let g = inverse * Vector3::from(*f);
                    std::array::from_fn(|i| g[i] - g[i].floor())
                })
                .collect();
            let out = Self {
                columns,
                fractional,
                ..self.clone()
            };
            for (before, after) in self.cartesian().iter().zip(out.cartesian()) {
                assert!(
                    same_site(&columns, before, &after),
                    "the change of basis moved an atom"
                );
            }
            out
        }

        /// The crystal as it is, and written other ways: turned, with its origin moved, with its
        /// atoms in another order, in two other primitive cells, then four of these at once.
        fn views(&self, seed: u64) -> Vec<(&'static str, Crystal)> {
            let q =
                Rotation3::from_axis_angle(&Unit::new_normalize(Vector3::new(0.3, -0.8, 0.5)), 1.1)
                    .into_inner();
            let shift = [0.1234, -0.3071, 0.4411];
            let order = shuffled(self.species.len(), seed);
            // The product of three shears (determinant 1) with entries up to 3.
            let m = Matrix3::new(1, 1, 0, 0, 1, 0, 0, 0, 1)
                * Matrix3::new(1, 0, 0, 0, 1, 2, 0, 0, 1)
                * Matrix3::new(1, 0, 0, 0, 1, 0, 1, 0, 1);
            vec![
                ("as built", self.clone()),
                ("rotated", self.rotated(&q)),
                ("origin shifted", self.shifted(shift)),
                (
                    "first atom on the cell boundary",
                    self.shifted(self.fractional[0].map(|x| -x - 3e-13)),
                ),
                ("atoms permuted", self.permuted(&order)),
                ("another primitive cell", self.rebased(&m)),
                (
                    "a strongly skewed primitive cell",
                    self.rebased(&Matrix3::new(1, 0, 0, 3, 1, 0, 2, 5, 1)),
                ),
                (
                    "rotated, shifted, permuted and in another cell",
                    self.rotated(&q).shifted(shift).permuted(&order).rebased(&m),
                ),
            ]
        }

        fn structure(&self) -> Structure<'_> {
            Structure::from_columns(self.columns, &self.fractional, &self.species)
        }

        fn axial(&self) -> Vec<[f64; 3]> {
            self.moments
                .iter()
                .map(|m| (self.axis * *m).into())
                .collect()
        }
    }

    fn hexagonal(a: f64, c: f64) -> Matrix3<f64> {
        let hex = Matrix3::new(
            a,
            0.0,
            0.0,
            -a / 2.0,
            a * 3.0f64.sqrt() / 2.0,
            0.0,
            0.0,
            0.0,
            c,
        );
        hex.transpose()
    }

    fn fcc(a: f64) -> Matrix3<f64> {
        (0.5 * a * Matrix3::new(0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0)).transpose()
    }

    /// A structure and its group from the tables of crystallography.
    struct Case {
        name: &'static str,
        crystal: Crystal,
        number: usize,
        symbol: &'static str,
        /// Operations of the group in the primitive cell (the point operations).
        operations: usize,
        point_group: &'static str,
    }

    /// One structure of each crystal system, and two cubic ones.
    fn catalog() -> Vec<Case> {
        let case = |name, crystal, number, symbol, operations, point_group| Case {
            name,
            crystal,
            number,
            symbol,
            operations,
            point_group,
        };
        let bohr = 1.889_726_124_565_062;
        // Triclinic `P-1`: two kinds of atom at generic positions, each with its image through
        // the inversion.
        let triclinic = Crystal::new(
            Matrix3::new(7.1, 1.3, 0.9, 0.0, 8.2, 1.7, 0.0, 0.0, 9.4),
            &[
                (3, orbit(&[(INVERSION, [0.; 3])], [0.13, 0.27, 0.41])),
                (5, orbit(&[(INVERSION, [0.; 3])], [0.62, 0.18, 0.33])),
            ],
        );
        // Monoclinic `P2_1/c` (unique axis b, beta 105 degrees): a screw axis and an inversion.
        let beta = 105f64.to_radians();
        let (a, b, c) = (9.5, 6.7, 11.3);
        let monoclinic_generators = [
            ([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [0., 0.5, 0.5]),
            (INVERSION, [0.; 3]),
        ];
        let monoclinic = Crystal::new(
            Matrix3::new(
                a,
                0.0,
                c * beta.cos(),
                0.0,
                b,
                0.0,
                0.0,
                0.0,
                c * beta.sin(),
            ),
            &[
                (6, orbit(&monoclinic_generators, [0.12, 0.31, 0.27])),
                (8, orbit(&monoclinic_generators, [0.41, 0.07, 0.19])),
            ],
        );
        // Orthorhombic `Pnma`: a general position (8 atoms) and one on the mirror plane (4 atoms).
        let pnma = [
            ([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], [0.5, 0., 0.5]),
            ([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [0., 0.5, 0.]),
            (INVERSION, [0.; 3]),
        ];
        let orthorhombic = Crystal::new(
            Matrix3::from_diagonal(&Vector3::new(10.5, 6.0, 7.7)),
            &[
                (12, orbit(&pnma, [0.137, 0.213, 0.371])),
                (8, orbit(&pnma, [0.19, 0.25, 0.43])),
            ],
        );
        // Tetragonal `P4_2/mnm`: rutile, titanium on the two corner sites, oxygen at (u, u, 0).
        let u = 0.305;
        let rutile = Crystal::new(
            Matrix3::from_diagonal(&Vector3::new(4.594 * bohr, 4.594 * bohr, 2.959 * bohr)),
            &[
                (22, vec![[0., 0., 0.], [0.5, 0.5, 0.5]]),
                (
                    8,
                    vec![
                        [u, u, 0.],
                        [-u, -u, 0.],
                        [0.5 + u, 0.5 - u, 0.5],
                        [0.5 - u, 0.5 + u, 0.5],
                    ],
                ),
            ],
        );
        // Trigonal `R-3m`: the rhombohedral cell of the A7 structure (arsenic), two atoms at
        // (u, u, u) and (-u, -u, -u) in the vectors of the hexagonal setting's thirds.
        let (ah, ch, u) = (3.76 * bohr, 10.55 * bohr, 0.227);
        let s3 = 3.0f64.sqrt();
        let rhombohedral = Crystal::new(
            Matrix3::new(
                ah / 2.0,
                -ah / (2.0 * s3),
                ch / 3.0,
                0.0,
                ah / s3,
                ch / 3.0,
                -ah / 2.0,
                -ah / (2.0 * s3),
                ch / 3.0,
            )
            .transpose(),
            &[(33, vec![[u, u, u], [-u, -u, -u]])],
        );
        // Hexagonal `P6_3/mmc`: hcp magnesium.
        let hcp = Crystal::new(
            hexagonal(3.21, 5.21),
            &[(12, vec![[1. / 3., 2. / 3., 0.25], [2. / 3., 1. / 3., 0.75]])],
        );
        // Cubic `Fd-3m`: diamond silicon, and `Fm-3m`: copper, both in the primitive fcc cell.
        let diamond = Crystal::new(fcc(5.43), &[(14, vec![[0., 0., 0.], [0.25, 0.25, 0.25]])]);
        let copper = Crystal::new(fcc(3.61), &[(29, vec![[0., 0., 0.]])]);
        vec![
            case("P-1", triclinic, 2, "P-1", 2, "-1"),
            case("P2_1/c", monoclinic, 14, "P2_1/c", 4, "2/m"),
            case("Pnma", orthorhombic, 62, "Pnma", 8, "mmm"),
            case("P4_2/mnm", rutile, 136, "P4_2/mnm", 16, "4/mmm"),
            case("R-3m", rhombohedral, 166, "R-3m", 12, "-3m"),
            case("P6_3/mmc", hcp, 194, "P6_3/mmc", 24, "6/mmm"),
            case("Fd-3m", diamond, 227, "Fd-3m", 48, "m-3m"),
            case("Fm-3m", copper, 225, "Fm-3m", 48, "m-3m"),
        ]
    }

    #[test]
    fn the_space_group_of_each_crystal_system_is_the_same_however_the_structure_is_written() {
        let ctx = Context::new(Some(1), 100_000_000).unwrap();
        let mut wrong = vec![];
        for (index, case) in catalog().into_iter().enumerate() {
            let name = case.name;
            for (view, crystal) in case.crystal.views(index as u64 + 1) {
                let structure = crystal.structure();
                let detection =
                    detect(&ctx, &structure, &Magnetism::None, Tolerances::DEFAULT).unwrap();
                let identity = detection.identify(&structure).unwrap();
                let found = &detection.operations;
                let read = (
                    identity.number,
                    identity.symbol.to_string(),
                    found.rotations.len(),
                    found.n_pure_translations,
                    found.point_group.symbol.to_string(),
                );
                let wanted = (
                    case.number,
                    case.symbol.to_string(),
                    case.operations,
                    1,
                    case.point_group.to_string(),
                );
                if read != wanted {
                    wrong.push(format!("{name} ({view}): {read:?}, expected {wanted:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Type-II nickel oxide in its four-atom rhombohedral cell (the cell of the spin-flip test):
    /// 24 operations of the species, 12 that keep the moments, 24 with the exchange of the spin
    /// channels (12 of them flipping), and the axial detection's own count.
    #[test]
    fn the_magnetic_operations_of_an_antiferromagnet_are_the_same_however_the_structure_is_written()
    {
        let a = 4.17 * 1.889_726_124_565_062;
        let rows = Matrix3::new(a, a / 2., a / 2., a / 2., a, a / 2., a / 2., a / 2., a);
        let columns = rows.transpose();
        let positions = [
            Vector3::new(0., 0., 0.),
            Vector3::new(0., a / 2., a / 2.),
            Vector3::new(a / 2., 0., 0.),
            Vector3::new(a / 2., a / 2., a / 2.),
        ];
        let inverse = columns.try_inverse().unwrap();
        let mut nickel_oxide = Crystal::new(columns, &[]);
        for (position, species, moment) in positions
            .iter()
            .zip([28, 28, 8, 8])
            .zip([2., -2., 0., 0.])
            .map(|((p, z), m)| (p, z, m))
        {
            nickel_oxide.fractional.push((inverse * position).into());
            nickel_oxide.species.push(species);
            nickel_oxide.moments.push(moment);
        }
        let ctx = Context::new(Some(1), 100_000_000).unwrap();
        let read = |crystal: &Crystal| {
            let structure = crystal.structure();
            let run = |magnetism: Magnetism| {
                detect(&ctx, &structure, &magnetism, Tolerances::DEFAULT).unwrap()
            };
            let species = run(Magnetism::None);
            let plain = run(Magnetism::Collinear(crystal.moments.clone()));
            let flipping = run(Magnetism::Collinear(crystal.moments.clone()).with_spin_flips());
            let axial = run(Magnetism::Axial(crystal.axial()));
            (
                species.counts(),
                plain.counts(),
                flipping.counts(),
                flipping.flipped_count(),
                axial.counts(),
            )
        };
        let built = read(&nickel_oxide);
        assert_eq!(built, ((24, 0), (12, 0), (24, 0), 12, built.4));
        assert!(
            built.4 .0 + built.4 .1 > 0,
            "the axial detection keeps the identity"
        );
        let mut wrong = vec![];
        for (view, crystal) in nickel_oxide.views(11) {
            let found = read(&crystal);
            if found != built {
                wrong.push(format!("{view}: {found:?}, as built {built:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
