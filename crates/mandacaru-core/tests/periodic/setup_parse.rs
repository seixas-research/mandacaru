//! Invalid native periodic requests must be refused before dataset indexing or setup.
use mandacaru_math::Context;
use mandacaru_paw::record::PawDataset;
use mandacaru_periodic::{setup::create_setup, setup::parse_input_json};
use serde_json::{json, Value};
use std::{path::PathBuf, sync::Arc};

fn request() -> Value {
    json!({"lattice": [6.,0.,0., 0.,6.,0., 0.,0.,6.],
           "grid_shape": [8,8,8],
           "atoms": [{"species":0,"symbol":"H","fractional":[0.,0.,0.]}],
           "kpoints": [{"fractional":[0.,0.,0.],"weight":1.}]})
}

#[test]
fn native_hubbard_setup_keeps_its_table_in_saved_crystal() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let root = std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH is unset");
    let path = PathBuf::from(root).join("lda-sr/Fe.parquet");
    let dataset = Arc::new(PawDataset::read(&ctx, &path).unwrap());
    let mut raw = request();
    raw["atoms"][0]["symbol"] = json!("Fe");
    raw["atoms"][0]["moment"] = json!(2.);
    raw["symmetry"] = json!(false);
    raw["hubbard_u"] = json!({"Fe": {"l": "d", "U": 4.0}});
    let setup = create_setup(&ctx, parse_input_json(&raw).unwrap(), vec![dataset]).unwrap();
    let expected = setup.hubbard.as_ref().unwrap().to_json();
    assert_eq!(
        setup
            .with_cell(&ctx, &setup.lattice)
            .unwrap()
            .hubbard
            .unwrap()
            .to_json(),
        expected
    );
    let crystal = setup.build(&ctx).unwrap();
    assert_eq!(crystal.hubbard.as_ref().unwrap().to_json(), expected);
    let file = std::env::temp_dir().join(format!(
        "mandacaru-native-hubbard-{}.json",
        std::process::id()
    ));
    crystal.save(file.to_str().unwrap()).unwrap();
    let loaded = mandacaru_periodic::Crystal::load(&ctx, file.to_str().unwrap()).unwrap();
    std::fs::remove_file(file).unwrap();
    assert_eq!(loaded.hubbard.unwrap().to_json(), expected);
}

#[test]
fn native_hubbard_rejects_invalid_option_and_single_precision() {
    let mut raw = request();
    raw["hubbard_u"] = json!({"Fe": 4.});
    assert!(parse_input_json(&raw).is_err());
    raw["hubbard_u"] = json!({"Fe": {"l": "d", "U": 4.}});
    raw["precision"] = json!("float32");
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let root = std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH is unset");
    let path = PathBuf::from(root).join("lda-sr/Fe.parquet");
    let dataset = Arc::new(PawDataset::read(&ctx, &path).unwrap());
    raw["atoms"][0]["symbol"] = json!("Fe");
    let error = match create_setup(&ctx, parse_input_json(&raw).unwrap(), vec![dataset]) {
        Ok(_) => panic!("single-precision DFT+U was accepted"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("float64"));
}

#[test]
fn native_hubbard_accepts_semilocal_spin_orbit_and_refuses_hybrid_spin_orbit() {
    let ctx = Context::new(Some(1), 128 << 20).unwrap();
    let root = std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH is unset");
    let path = PathBuf::from(&root).join("lda-fr/Fe.parquet");
    let dataset = Arc::new(PawDataset::read(&ctx, &path).unwrap());
    let mut raw = request();
    raw["atoms"][0]["symbol"] = json!("Fe");
    raw["spinor"] = json!(true);
    raw["hubbard_u"] = json!({"Fe": {"l": "d", "U": 4.}});
    let setup = create_setup(&ctx, parse_input_json(&raw).unwrap(), vec![dataset.clone()])
        .expect("semilocal spin-orbit DFT+U is supported");
    assert!(setup.spinor);
    assert!(setup.hubbard.is_some());
    assert!(!setup.spin_orbit_projectors.is_empty());

    raw["functional"] = json!("hse06");
    let error = match create_setup(&ctx, parse_input_json(&raw).unwrap(), vec![dataset]) {
        Ok(_) => panic!("hybrid spin-orbit DFT+U was accepted"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("spinor") || error.to_string().contains("hse06"),
        "{error}"
    );
}

#[test]
fn native_hubbard_on_a_symmetry_reduced_mesh_carries_the_operations_that_complete_it() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let root = std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH is unset");
    let path = PathBuf::from(root).join("lda-sr/Fe.parquet");
    let dataset = Arc::new(PawDataset::read(&ctx, &path).unwrap());
    let mut raw = request();
    raw["atoms"][0]["symbol"] = json!("Fe");
    raw["symmetry"] = json!(true);
    raw["hubbard_u"] = json!({"Fe": {"l": "d", "U": 4.}});
    let setup = create_setup(&ctx, parse_input_json(&raw).unwrap(), vec![dataset]).unwrap();
    let crystal = setup
        .build(&ctx)
        .expect("DFT+U on a reduced mesh is built (HU-4)");
    assert!(!crystal.permutations.is_empty(), "the cubic group is kept");
    let group = crystal
        .description
        .as_ref()
        .and_then(|d| d.point_group.as_ref());
    assert_eq!(group.map(|g| g.len()), Some(crystal.permutations.len()));
}

#[test]
fn malformed_vectors_and_values_are_errors_not_panics_or_defaults() {
    let mut cases = Vec::new();
    for shape in [
        json!([]),
        json!([8, 8]),
        json!([8, 8, 0]),
        json!([8, 8, "8"]),
    ] {
        let mut input = request();
        input["grid_shape"] = shape;
        cases.push(input);
    }
    for value in [json!([]), json!([0., 0.]), json!([0., 0., "x"])] {
        let mut input = request();
        input["atoms"][0]["fractional"] = value.clone();
        cases.push(input);
        let mut input = request();
        input["kpoints"][0]["fractional"] = value;
        cases.push(input);
    }
    let mut input = request();
    input["lattice"][0] = json!("invalid");
    cases.push(input);
    let mut input = request();
    input["atoms"][0]["species"] = json!("invalid");
    cases.push(input);
    let mut input = request();
    input["kpoints"][0]["weight"] = json!("invalid");
    cases.push(input);
    for (field, value) in [
        ("kpoints", json!([])),
        ("kpoints", json!("invalid")),
        ("spinor", json!("true")),
        ("spin", json!(1)),
        ("symmetry", json!(1)),
        ("functional", json!(42)),
        ("precision", json!(false)),
        ("sigma", json!("invalid")),
        ("filter_cutoff", json!("invalid")),
    ] {
        let mut input = request();
        input[field] = value;
        cases.push(input);
    }
    let mut input = request();
    input["atoms"][0]["symbol"] = json!(42);
    cases.push(input);
    for input in cases {
        assert!(parse_input_json(&input).is_err(), "accepted {input}");
    }
}

#[test]
fn unsupported_calculation_options_are_not_silently_ignored() {
    for name in [
        "hubbard",
        "ghosts",
        "diffuse",
        "energy_shift",
        "confinement_potential",
        "polarization_method",
        "zeta_split",
        "size",
        "basis",
    ] {
        let mut input = request();
        input[name] = json!("requested");
        let error = parse_input_json(&input).err().unwrap();
        assert!(error.to_string().contains(name), "{error}");
    }
    let mut input = request();
    // A charged cell is a supported request (neutralizing background): the charge is carried.
    input["charge"] = json!(1.);
    assert_eq!(parse_input_json(&input).unwrap().charge, Some(1.));
    input["charge"] = json!(0.);
    assert!(parse_input_json(&input).is_ok());
    // A screened hybrid is a supported functional of the periodic setup (its mesh is reduced by
    // time reversal alone, see `setup/parse.rs`), so the request parses; the setup still refuses an atom whose dataset
    // is not supplied, before any dataset is read.
    input["functional"] = json!("hse06");
    let parsed = parse_input_json(&input).expect("an hse06 request parses");
    assert_eq!(parsed.functional, "hse06");
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let error = create_setup(&ctx, parsed, vec![]).err().unwrap();
    assert!(error.to_string().contains("dataset index"), "{error}");
}

#[test]
fn unsupported_spinor_and_invalid_dataset_indices_are_refused() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut spinor = request();
    spinor["spinor"] = json!(true);
    let error = create_setup(
        &ctx,
        parse_input_json(&spinor).unwrap(),
        vec![dataset(&ctx, "lda-sr", "H")],
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("spin-orbit"));
    let error = create_setup(&ctx, parse_input_json(&request()).unwrap(), vec![])
        .err()
        .unwrap();
    assert!(error.to_string().contains("dataset index"));
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn collinear_moments_select_two_spins_and_keep_the_moment_preserving_symmetry() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let mut input = request();
    input["atoms"][0]["moment"] = json!(0.7);
    let setup = create_setup(
        &ctx,
        parse_input_json(&input).unwrap(),
        vec![dataset(&ctx, "lda-sr", "H")],
    )
    .unwrap();
    assert_eq!(setup.spins, 2);
    assert_eq!(setup.moments, [0.7]);
    assert!(
        setup.symmetry.is_some(),
        "a collinear moment keeps the operations that preserve it"
    );
    let strained = setup.with_cell(&ctx, &(setup.lattice * 1.01)).unwrap();
    assert_eq!(strained.spins, 2);
    assert_eq!(strained.moments, [0.7]);
}

/// `symmetry` is `true`, `false` or "time_reversal" (no operation, `k` and `-k` paired on a
/// magnet's mesh); anything else is refused by name.
#[test]
fn symmetry_is_true_false_or_time_reversal() {
    let mut input = request();
    assert!(parse_input_json(&input).unwrap().symmetry);
    for (value, symmetry, paired) in [
        (json!(true), true, false),
        (json!(false), false, false),
        (json!("time_reversal"), false, true),
    ] {
        input["symmetry"] = value;
        let parsed = parse_input_json(&input).unwrap();
        assert_eq!(
            (parsed.symmetry, parsed.collinear.time_reversal),
            (symmetry, paired)
        );
    }
    for bad in [json!("tr"), json!(1), json!(null)] {
        input["symmetry"] = bad;
        let error = parse_input_json(&input).err().unwrap();
        assert!(error.to_string().contains("symmetry must be"), "{error}");
    }
}

/// A collinear magnet keeps the operations that exchange the spin channels unless the run cannot
/// average a spin-resolved quantity with that exchange: DFT+U, a hybrid, a meta-GGA. The reason
/// is a sentence, the same one the run log prints.
#[test]
fn a_run_that_cannot_exchange_the_spin_channels_says_why() {
    let mut input = request();
    input["atoms"] = json!([
        {"species": 0, "symbol": "Fe", "fractional": [0., 0., 0.], "moment": 2.},
        {"species": 0, "symbol": "Fe", "fractional": [0.5, 0.5, 0.5], "moment": -2.},
    ]);
    let declined = |input: &Value| {
        parse_input_json(input)
            .unwrap()
            .spin_flip_declined()
            .unwrap()
    };
    assert_eq!(declined(&input), None);
    input["hubbard_u"] = json!({"Fe": {"l": "d", "U": 4.0}});
    assert!(declined(&input).unwrap().contains("DFT+U"));
    input["hubbard_u"] = Value::Null;
    for (functional, mentions) in [
        ("hse06", "exact exchange"),
        ("r2scan", "meta-GGA"),
        ("pbe+rvv10", "rVV10"),
    ] {
        input["functional"] = json!(functional);
        assert!(declined(&input).unwrap().contains(mentions), "{functional}");
    }
    input["functional"] = json!("pbe");
    assert_eq!(declined(&input), None);
}

/// Time reversal on a mesh without operations pairs the points of a mesh the setup reduces, for a
/// scalar collinear crystal: whatever cannot be served is refused by name, before any dataset is
/// used (an option that is not honored never runs another calculation). A spin-orbit crystal with
/// moments or with two spin channels (even with no moment), a hybrid magnet and explicit k points
/// are each refused; a plain scalar magnet on a mesh is not. A real-time field is no refusal: the
/// propagation lists the whole mesh itself and says why.
#[test]
fn time_reversal_without_symmetry_refuses_what_it_cannot_serve() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let mut input = request();
    input.as_object_mut().unwrap().remove("kpoints");
    input["mesh"] = json!({"size": [2, 2, 2], "gamma": true});
    input["atoms"][0]["moment"] = json!(0.7);
    input["symmetry"] = json!("time_reversal");
    let refusal = |input: &Value| {
        let parsed = parse_input_json(input).unwrap();
        assert!(parsed.time_reversal_refusal().unwrap().is_some(), "{input}");
        create_setup(&ctx, parsed, vec![])
            .err()
            .unwrap()
            .to_string()
    };
    let mut spinor_moment = input.clone();
    spinor_moment["spinor"] = json!(true);
    let mut spinor_channels = spinor_moment.clone();
    spinor_channels["atoms"][0]["moment"] = json!(0.);
    spinor_channels["spin"] = json!(true);
    let mut hybrid = input.clone();
    hybrid["functional"] = json!("hse06");
    let mut explicit = input.clone();
    explicit.as_object_mut().unwrap().remove("mesh");
    explicit["kpoints"] = json!([{"fractional": [0., 0., 0.], "weight": 1.}]);
    for (what, case, mentions) in [
        ("a spinor with a moment", &spinor_moment, "spin-orbit"),
        ("a spinor with two channels", &spinor_channels, "spin-orbit"),
        ("a hybrid magnet", &hybrid, "hybrid"),
        ("explicit k points", &explicit, "explicit k points"),
    ] {
        let message = refusal(case);
        assert!(message.contains(mentions), "{what}: {message}");
        assert!(message.contains("time_reversal"), "{what}: {message}");
    }
    // A scalar magnet on a mesh, and a crystal with no moment at all, are served.
    assert!(parse_input_json(&input)
        .unwrap()
        .time_reversal_refusal()
        .unwrap()
        .is_none());
    input["atoms"][0]["moment"] = json!(0.);
    assert!(parse_input_json(&input)
        .unwrap()
        .time_reversal_refusal()
        .unwrap()
        .is_none());
}

#[test]
fn mixed_relativistic_exchange_flags_are_refused() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let hydrogen = dataset(&ctx, "lda-sr", "H");
    let mut lithium = dataset(&ctx, "lda-sr", "Li");
    Arc::get_mut(&mut lithium).unwrap().relativistic_exchange = !hydrogen.relativistic_exchange;
    let mut input = request();
    input["atoms"] = json!([
        {"species": 0, "symbol": "H", "fractional": [0., 0., 0.]},
        {"species": 1, "symbol": "Li", "fractional": [0.5, 0.5, 0.5]}
    ]);
    let error = create_setup(
        &ctx,
        parse_input_json(&input).unwrap(),
        vec![hydrogen, lithium],
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("mix relativistic"), "{error}");
}

#[test]
fn malformed_kpoint_weights_are_refused_before_setup() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let valid = parse_input_json(&request()).unwrap();
    for weights in [vec![], vec![0.], vec![0.5], vec![f64::NAN], vec![1., 0.]] {
        let mut input = valid.clone();
        input.weights = weights;
        let error = create_setup(&ctx, input, vec![]).err().unwrap();
        assert!(error.to_string().contains("k-point"), "{error}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

fn dataset(ctx: &Context, set: &str, symbol: &str) -> Arc<PawDataset> {
    let root = std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH is required");
    let path = PathBuf::from(root)
        .join(set)
        .join(format!("{symbol}.parquet"));
    Arc::new(PawDataset::read(ctx, &path).unwrap())
}

#[test]
fn semicore_shells_match_the_existing_basis_and_share_species_data() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let sodium = dataset(&ctx, "lda-sr", "Na");
    let request = json!({
        "lattice": [12.,0.,0., 0.,12.,0., 0.,0.,12.],
        "grid_shape": [8,8,8],
        "atoms": [
            {"species":0,"symbol":"Na","fractional":[0.,0.,0.]},
            {"species":0,"symbol":"Na","fractional":[0.5,0.5,0.5]}
        ],
        "symmetry": false
    });
    let setup = create_setup(&ctx, parse_input_json(&request).unwrap(), vec![sodium]).unwrap();
    let shells = setup.shells.shells();
    assert_eq!(shells.len(), 6);
    assert_eq!(
        shells.iter().map(|s| s.l).collect::<Vec<_>>(),
        [0, 0, 1, 0, 0, 1]
    );
    for i in 0..3 {
        assert!(Arc::ptr_eq(&shells[i].radial, &shells[i + 3].radial));
    }
    for first in setup.projectors.iter().filter(|p| p.atom == 0) {
        let second = setup
            .projectors
            .iter()
            .find(|p| p.atom == 1 && p.l == first.l && p.m == first.m && p.index == first.index)
            .unwrap();
        assert!(Arc::ptr_eq(&first.radial, &second.radial));
    }
    let operators = setup.operators().unwrap();
    let a = setup.projectors.iter().position(|p| p.atom == 0).unwrap();
    let b = setup.projectors.iter().position(|p| p.atom == 1).unwrap();
    assert!(operators.ion_operator[(a, a)].norm() > 1e-10);
    assert!((operators.ion_operator[(a, a)] - operators.ion_operator[(b, b)]).norm() < 1e-12);
    let atom_datasets: Vec<_> = setup
        .atoms_species
        .iter()
        .map(|&i| setup.datasets[i].clone())
        .collect();
    let stored = mandacaru_periodic::setup::blocks::store_multipole_blocks(
        &ctx,
        &operators.blocks,
        setup.projectors.len(),
    )
    .unwrap();
    let rebuilt_ops = mandacaru_periodic::setup::blocks::raw_operators(
        &setup.projectors,
        &atom_datasets,
        &setup.channels,
    )
    .unwrap();
    let rebuilt = mandacaru_periodic::setup::blocks::store_multipole_blocks(
        &ctx,
        &rebuilt_ops.blocks,
        setup.projectors.len(),
    )
    .unwrap();
    assert_eq!(stored.as_slice(), rebuilt.as_slice());
    assert!(mandacaru_periodic::setup::blocks::operators(
        &setup.projectors,
        &setup.datasets,
        &setup.channels,
    )
    .is_err());
    let description = setup.description.as_ref().unwrap();
    assert_eq!(description.projector_basis, "raw");
    assert_eq!(description.tables.len(), 3);
    assert_eq!(description.function_table, [0, 1, 2, 2, 2, 0, 1, 2, 2, 2]);
    // Samples from the active SZ pseudo_basis path with the same lattice grid,
    // default confinement and cutoff pi/1.5 Bohr^-1, using lda-sr/Na.parquet
    // (SHA-256 b7f3e0493bcfaedb4d9f83f800200d8c52521163d85b88303f38b1da0a696b31).
    let reference = [
        [
            -1.0731954315219443,
            -1.071173397515892,
            -0.9114567134754544,
            0.03977921418862721,
        ],
        [
            -0.05312238329546367,
            -0.05257590525468026,
            -0.009766843468821684,
            0.1589884447923307,
        ],
        [
            0.003951766880833864,
            0.04340632425266938,
            0.35224272768557185,
            -0.0334385681080411,
        ],
    ];
    for (table, expected) in description.tables.iter().zip(reference) {
        for (index, value) in [0, 10, 100, 500].into_iter().zip(expected) {
            assert!(
                (table.values[index] - value).abs() < 1e-9,
                "radial table l={}, index={index}: {} != {value}",
                table.l,
                table.values[index]
            );
        }
    }
}

#[test]
fn operators_use_each_atoms_species_even_when_dataset_order_differs() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let sodium = dataset(&ctx, "lda-sr", "Na");
    let hydrogen = dataset(&ctx, "lda-sr", "H");
    let request = json!({
        "lattice": [14.,0.,0., 0.,14.,0., 0.,0.,14.],
        "grid_shape": [8,8,8],
        "atoms": [
            {"species":1,"symbol":"H","fractional":[0.,0.,0.]},
            {"species":0,"symbol":"Na","fractional":[0.3,0.3,0.3]},
            {"species":1,"symbol":"H","fractional":[0.6,0.6,0.6]}
        ],
        "symmetry": false
    });
    let setup = create_setup(
        &ctx,
        parse_input_json(&request).unwrap(),
        vec![sodium, hydrogen],
    )
    .unwrap();
    let atom_datasets: Vec<_> = setup
        .atoms_species
        .iter()
        .map(|&s| setup.datasets[s].clone())
        .collect();
    let operators = mandacaru_periodic::setup::blocks::operators(
        &setup.projectors,
        &atom_datasets,
        &setup.channels,
    )
    .unwrap();
    let raw = mandacaru_periodic::setup::blocks::raw_operators(
        &setup.projectors,
        &atom_datasets,
        &setup.channels,
    )
    .unwrap();
    for atom in 0..3 {
        let (index, _) = setup
            .projectors
            .iter()
            .enumerate()
            .find(|(_, p)| p.atom == atom && p.l == 0 && p.m == 0 && p.index == 0)
            .unwrap();
        let channel = &setup.datasets[setup.atoms_species[atom]].channels[&0];
        let expected_d = channel.coupling.data()[0];
        let expected_q = channel.overlap_correction.data()[0];
        assert!(expected_d.abs() > 1e-10 && expected_q.abs() > 1e-10);
        assert!((operators.ion_operator[(index, index)].re - expected_d).abs() < 1e-12);
        assert!((operators.augmentation[(index, index)].re - expected_q).abs() < 1e-12);
        let (d, q) = mandacaru_paw::basis_blocks::projector_basis_transform(
            channel.vanderbilt.data(),
            channel.coupling.data(),
            channel.overlap_correction.data(),
            channel.projectors.len(),
            "raw",
        )
        .unwrap();
        assert!((raw.ion_operator[(index, index)].re - d[0]).abs() < 1e-10);
        assert!((raw.augmentation[(index, index)].re - q[0]).abs() < 1e-10);
        let moment = setup
            .channels
            .iter()
            .position(|&c| c == (atom, 0, 0))
            .unwrap();
        assert!(operators.blocks[moment][(index, index)].norm() > 1e-10);
    }
}

#[test]
fn spin_orbit_dataset_is_not_silently_used_as_scalar() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let silicon = dataset(&ctx, "lda-fr", "Si");
    assert!(!silicon.spin_orbit.is_empty());
    let mut input = request();
    input["atoms"][0]["symbol"] = json!("Si");
    let error = create_setup(&ctx, parse_input_json(&input).unwrap(), vec![silicon])
        .err()
        .unwrap();
    assert!(error.to_string().contains("spin-orbit"), "{error}");
}

#[test]
fn spinor_setup_keeps_distinct_spin_orbit_projectors() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let silicon = dataset(&ctx, "lda-fr", "Si");
    let mut input = request();
    input["atoms"][0]["symbol"] = json!("Si");
    input["spinor"] = json!(true);
    let setup = create_setup(&ctx, parse_input_json(&input).unwrap(), vec![silicon]).unwrap();
    assert_eq!(setup.spins, 1);
    assert!(setup.spinor && setup.time_reversal && setup.symmetry.is_some());
    assert!(!setup.spin_orbit_projectors.is_empty());
    assert!(!setup.spin_orbit_couplings.is_empty());
    let strained = setup.with_cell(&ctx, &(setup.lattice * 1.01)).unwrap();
    assert_eq!(
        strained.spin_orbit_projectors.len(),
        setup.spin_orbit_projectors.len()
    );
    assert!(strained.time_reversal);
}

#[test]
fn empty_bound_channels_follow_the_active_basis_selection() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for (symbol, expected_l) in [("Ca", vec![0, 0, 1, 2]), ("Li", vec![0]), ("Be", vec![0])] {
        let ds = dataset(&ctx, "lda-sr", symbol);
        let input = json!({
            "lattice": [14.,0.,0., 0.,14.,0., 0.,0.,14.],
            "grid_shape": [8,8,8],
            "atoms": [{"species":0,"symbol":symbol,"fractional":[0.,0.,0.]}],
            "symmetry": false
        });
        let setup = create_setup(&ctx, parse_input_json(&input).unwrap(), vec![ds]).unwrap();
        assert_eq!(
            setup
                .shells
                .shells()
                .iter()
                .map(|s| s.l)
                .collect::<Vec<_>>(),
            expected_l,
            "{symbol}"
        );
        if symbol == "Ca" {
            let table = &setup.description.as_ref().unwrap().tables[3];
            // Production SZ calcium d orbital at the same confinement and filter cutoff.
            for (i, expected) in [
                (0, 1.2886763166880412e-06),
                (100, 0.012890955375185009),
                (500, 0.1970501719773982),
            ] {
                assert!(
                    (table.values[i] - expected).abs() < 1e-9,
                    "Ca d table[{i}] = {}, expected {expected}",
                    table.values[i]
                );
            }
        }
    }
}

#[test]
fn multiple_zeta_tables_match_the_active_basis_and_keep_semicore_single() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let mut input = request();
    input["atoms"][0]["symbol"] = json!("Si");
    input["symmetry"] = json!(false);
    input["basis_size"] = json!("DZ");
    input["lattice"] = json!([12., 0., 0., 0., 12., 0., 0., 0., 12.]);
    let setup = create_setup(
        &ctx,
        parse_input_json(&input).unwrap(),
        vec![dataset(&ctx, "lda-sr", "Si")],
    )
    .unwrap();
    assert_eq!(
        setup
            .shells
            .shells()
            .iter()
            .map(|s| s.l)
            .collect::<Vec<_>>(),
        [0, 0, 1, 1]
    );
    let tables = &setup.description.as_ref().unwrap().tables;
    assert_eq!(tables.len(), 4);
    for (table, expected_l) in tables.iter().zip([0, 0, 1, 1]) {
        assert_eq!(table.l, expected_l);
        assert!(table.values.iter().all(|v| v.is_finite()));
        let peak = table.values.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(
            peak > 0.05,
            "l={} radial table is unexpectedly tiny",
            table.l
        );
        assert!(
            table.values.last().unwrap().abs() < 1e-6,
            "l={} radial table does not vanish at cutoff",
            table.l
        );
    }
    // First and second zeta radial profiles must be distinct for both s and p shells.
    assert!(tables[0]
        .values
        .iter()
        .zip(&tables[1].values)
        .any(|(a, b)| (a - b).abs() > 1e-3));
    assert!(tables[2]
        .values
        .iter()
        .zip(&tables[3].values)
        .any(|(a, b)| (a - b).abs() > 1e-3));
    let mut ca = input.clone();
    ca["atoms"][0]["symbol"] = json!("Ca");
    let setup = create_setup(
        &ctx,
        parse_input_json(&ca).unwrap(),
        vec![dataset(&ctx, "lda-sr", "Ca")],
    )
    .unwrap();
    assert_eq!(
        setup
            .shells
            .shells()
            .iter()
            .map(|s| s.l)
            .collect::<Vec<_>>(),
        [0, 0, 0, 1, 2, 2]
    );
    for (size, expected) in [("TZ", 6), ("QZ", 8)] {
        let mut input = input.clone();
        input["basis_size"] = json!(size);
        let setup = create_setup(
            &ctx,
            parse_input_json(&input).unwrap(),
            vec![dataset(&ctx, "lda-sr", "Si")],
        )
        .unwrap();
        assert_eq!(setup.shells.shells().len(), expected, "{size}");
    }
    input["basis_size"] = json!("invalid");
    let error = create_setup(&ctx, parse_input_json(&input).unwrap(), vec![])
        .err()
        .unwrap();
    assert!(error.to_string().contains("basis size"));
}

#[test]
fn polarized_tables_match_the_active_silicon_basis() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let mut input = request();
    input["atoms"][0]["symbol"] = json!("Si");
    input["symmetry"] = json!(false);
    input["lattice"] = json!([12., 0., 0., 0., 12., 0., 0., 0., 12.]);
    input["basis_size"] = json!("DZ2P");
    let setup = create_setup(
        &ctx,
        parse_input_json(&input).unwrap(),
        vec![dataset(&ctx, "lda-sr", "Si")],
    )
    .unwrap();
    assert_eq!(
        setup
            .shells
            .shells()
            .iter()
            .map(|s| s.l)
            .collect::<Vec<_>>(),
        [0, 0, 1, 1, 2, 2]
    );
    let pol_tables = &setup.description.as_ref().unwrap().tables[4..];
    assert_eq!(pol_tables.len(), 2);
    for table in pol_tables {
        assert_eq!(table.l, 2);
        assert!(table.values.iter().all(|v| v.is_finite()));
        assert!(
            table.values[0].abs() < 1e-3,
            "d polarization orbital must vanish near r=0, got {}",
            table.values[0]
        );
        let peak = table.values.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(peak > 0.05, "d polarization peak {peak} is too small");
        assert!(
            table.values.last().unwrap().abs() < 1e-6,
            "d polarization orbital does not vanish at cutoff"
        );
    }
    assert!(pol_tables[0]
        .values
        .iter()
        .zip(&pol_tables[1].values)
        .any(|(a, b)| (a - b).abs() > 1e-3));
}

#[test]
fn f_channel_setup_builds_symmetry_through_multipole_degree_six() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let mut input = request();
    input["atoms"][0]["symbol"] = json!("Ce");
    let setup = create_setup(
        &ctx,
        parse_input_json(&input).unwrap(),
        vec![dataset(&ctx, "lda-sr", "Ce")],
    )
    .unwrap();
    assert!(setup.channels.iter().any(|&(_, l, _)| l == 6));
    let symmetry = setup.symmetry.as_ref().unwrap();
    assert_eq!(symmetry.harmonic(0, 6).shape(), (13, 13));
}

#[test]
fn mixed_channel_moments_match_the_existing_silicon_builder() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let silicon = dataset(&ctx, "lda-sr", "Si");
    let mut input = request();
    input["atoms"][0]["symbol"] = json!("Si");
    input["symmetry"] = json!(false);
    let setup = create_setup(&ctx, parse_input_json(&input).unwrap(), vec![silicon]).unwrap();
    let projector = setup
        .projectors
        .iter()
        .find(|p| p.l == 0 && p.m == 0 && p.index == 0)
        .unwrap();
    let ds = &setup.datasets[0];
    let radius = ds.r.as_slice()[100];
    let x = [radius];
    let zero = [0.];
    let images = [[0., 0., 0.]];
    let phases = [num_complex::Complex64::new(1., 0.)];
    let spline = projector.radial.spline(0).unwrap();
    let call = mandacaru_math::kernels::ShellImages {
        xyz: [&x, &zero, &zero],
        center: projector.center,
        images: &images,
        phases: &phases,
        support: projector.radial.extent(),
        spline: &spline,
        ms: &[0],
        derivative: -1,
    };
    let mut sample = [num_complex::Complex64::new(0., 0.)];
    mandacaru_math::kernels::bloch_shell(&ctx, &call, &[0], 1, &mut sample).unwrap();
    let expected =
        ds.channels[&0].raw_projectors[0].as_slice()[100] / (4. * std::f64::consts::PI).sqrt();
    assert!((sample[0].re - expected).abs() < 1e-10);
    let operators = mandacaru_periodic::setup::blocks::operators(
        &setup.projectors,
        &setup.datasets,
        &setup.channels,
    )
    .unwrap();
    let raw = mandacaru_periodic::setup::blocks::raw_operators(
        &setup.projectors,
        &setup.datasets,
        &setup.channels,
    )
    .unwrap();
    for l in [0u32, 1] {
        let channel = &setup.datasets[0].channels[&l];
        let n = channel.projectors.len();
        let (d, q) = mandacaru_paw::basis_blocks::projector_basis_transform(
            channel.vanderbilt.data(),
            channel.coupling.data(),
            channel.overlap_correction.data(),
            n,
            "raw",
        )
        .unwrap();
        for i in 0..n {
            for j in 0..n {
                let a = setup
                    .projectors
                    .iter()
                    .position(|p| p.l == l as usize && p.m == 0 && p.index == i)
                    .unwrap();
                let b = setup
                    .projectors
                    .iter()
                    .position(|p| p.l == l as usize && p.m == 0 && p.index == j)
                    .unwrap();
                assert!((raw.ion_operator[(a, b)].re - d[i * n + j]).abs() < 1e-10);
                assert!((raw.augmentation[(a, b)].re - q[i * n + j]).abs() < 1e-10);
            }
        }
    }
    let moment = setup.channels.iter().position(|&c| c == (0, 1, 0)).unwrap();
    // Dual and raw s-p L=1 moments must be real, symmetric, nonzero, and related by the
    // channel Vanderbilt matrices: B_s * raw_sp * B_p^T == dual_sp.
    let ch_s = &setup.datasets[0].channels[&0];
    let ch_p = &setup.datasets[0].channels[&1];
    let ns = ch_s.projectors.len();
    let np = ch_p.projectors.len();
    let b_s = nalgebra::DMatrix::from_row_slice(ns, ns, ch_s.vanderbilt.data());
    let b_p = nalgebra::DMatrix::from_row_slice(np, np, ch_p.vanderbilt.data());
    let mut dual_sp = nalgebra::DMatrix::zeros(ns, np);
    let mut raw_sp = nalgebra::DMatrix::zeros(ns, np);
    for i in 0..ns {
        for j in 0..np {
            let a = setup
                .projectors
                .iter()
                .position(|p| p.l == 0 && p.m == 0 && p.index == i)
                .unwrap();
            let b = setup
                .projectors
                .iter()
                .position(|p| p.l == 1 && p.m == 0 && p.index == j)
                .unwrap();
            let dual_ab = operators.blocks[moment][(a, b)];
            let dual_ba = operators.blocks[moment][(b, a)];
            assert!(
                dual_ab.im.abs() < 1e-12,
                "dual s-p ({i},{j}) not real: {dual_ab}"
            );
            assert!(
                (dual_ab - dual_ba).norm() < 1e-12,
                "dual s-p ({i},{j}) not symmetric: {dual_ab} vs {dual_ba}"
            );
            let raw_ab = raw.blocks[moment][(a, b)];
            let raw_ba = raw.blocks[moment][(b, a)];
            assert!(
                raw_ab.im.abs() < 1e-12,
                "raw s-p ({i},{j}) not real: {raw_ab}"
            );
            assert!(
                (raw_ab - raw_ba).norm() < 1e-10,
                "raw s-p ({i},{j}) not symmetric: {raw_ab} vs {raw_ba}"
            );
            dual_sp[(i, j)] = dual_ab.re;
            raw_sp[(i, j)] = raw_ab.re;
        }
    }
    assert!(dual_sp.norm() > 1e-3, "dual s-p moment block vanished");
    assert!(raw_sp.norm() > 1e-3, "raw s-p moment block vanished");
    let reconstructed = &b_s * &raw_sp * b_p.transpose();
    assert!(
        (&reconstructed - &dual_sp).norm() < 1e-9,
        "B_s * raw_sp * B_p^T != dual_sp: diff={}",
        (&reconstructed - &dual_sp).norm()
    );
}

#[test]
fn the_crystal_setup_and_build_run_on_the_context_threads() {
    // A kernel outside a context's policy takes `available_parallelism()` workers, and the context
    // records none of them: the build's kernels must be counted, and bounded by its two threads.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let root = std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH is unset");
    let dataset =
        Arc::new(PawDataset::read(&ctx, &PathBuf::from(root).join("lda-sr/H.parquet")).unwrap());
    let mut raw = request();
    raw["grid_shape"] = json!([24, 24, 24]);
    let setup = create_setup(&ctx, parse_input_json(&raw).unwrap(), vec![dataset]).unwrap();
    let before = ctx.workers_total();
    setup.build(&ctx).unwrap();
    assert!(
        ctx.workers_total() > before,
        "no kernel of the build ran on the context's workers"
    );
    assert!(
        ctx.workers_peak() <= 2,
        "the setup used {} workers on a 2-thread context",
        ctx.workers_peak()
    );
}

#[test]
fn charged_cell_refuses_nonfinite_or_nonpositive_electron_count() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let root = std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH is unset");
    let dataset =
        Arc::new(PawDataset::read(&ctx, &PathBuf::from(root).join("lda-sr/H.parquet")).unwrap());

    let mut nonfinite = parse_input_json(&request()).unwrap();
    nonfinite.charge = Some(f64::NAN);
    let err_nan = create_setup(&ctx, nonfinite, vec![dataset.clone()])
        .err()
        .unwrap();
    assert!(err_nan.to_string().contains("finite"), "{err_nan}");

    let mut depleted = parse_input_json(&request()).unwrap();
    depleted.charge = Some(dataset.valence_charge);
    let err_zero = create_setup(&ctx, depleted, vec![dataset.clone()])
        .err()
        .unwrap();
    assert!(
        err_zero.to_string().contains("positive electron"),
        "{err_zero}"
    );

    let mut valid_charged = parse_input_json(&request()).unwrap();
    valid_charged.charge = Some(0.5);
    let crystal = create_setup(&ctx, valid_charged, vec![dataset])
        .unwrap()
        .build(&ctx)
        .unwrap();
    assert!((crystal.electrons - 0.5).abs() < 1e-12);
}

#[test]
fn scalar_crystal_accepts_fr_dataset_and_refuses_incompatible_starts() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let root = std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH is unset");
    let fr =
        Arc::new(PawDataset::read(&ctx, &PathBuf::from(&root).join("lda-fr/Fe.parquet")).unwrap());
    let sr =
        Arc::new(PawDataset::read(&ctx, &PathBuf::from(&root).join("lda-sr/Fe.parquet")).unwrap());

    // Scalar crystal (spinor=false) with an FR dataset omits SO projectors and uses scalar channels.
    let mut raw = request();
    raw["atoms"][0]["symbol"] = json!("Fe");
    raw["atoms"][0]["moment"] = json!(2.);
    raw["symmetry"] = json!(false);
    let setup = create_setup(&ctx, parse_input_json(&raw).unwrap(), vec![fr.clone()]).unwrap();
    assert!(!setup.spinor);
    assert!(setup.spin_orbit_projectors.is_empty());
    let crystal = setup.build(&ctx).unwrap();
    assert!(!crystal.spinor);

    // Off-z moment on a scalar crystal is Invalid.
    let err_offz = mandacaru_periodic::setup::create_setup_directed(
        &ctx,
        parse_input_json(&raw).unwrap(),
        vec![[1., 0., 0.]],
        vec![fr],
    )
    .err()
    .unwrap();
    assert!(
        matches!(err_offz, mandacaru_math::Error::Invalid(_)),
        "{err_offz}"
    );

    // Spinor=true on a scalar-relativistic dataset without SO projectors is Invalid.
    raw["spinor"] = json!(true);
    let err_sr = create_setup(&ctx, parse_input_json(&raw).unwrap(), vec![sr])
        .err()
        .unwrap();
    assert!(
        matches!(err_sr, mandacaru_math::Error::Invalid(_)),
        "{err_sr}"
    );
}
