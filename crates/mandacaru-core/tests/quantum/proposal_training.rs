use mandacaru_math::Context;
use mandacaru_quantum::{
    search::learning::data::Dataset, search::learning::training, search::learning::training::Model,
    search::learning::training::Options,
};
use serde_json::json;

fn observations() -> String {
    let mut problems = serde_json::Map::new();
    let mut records = Vec::new();
    for group in 0..3 {
        let identity = format!("group{group}");
        problems.insert(identity.clone(),json!({"format":"mandacaru-search-problem","version":1,
            "num_qubits":4,"spatial_orbitals":2,"num_particles":[1,0],"mapping":"jordan_wigner",
            "hamiltonian":[["ZIII",0.3+group as f64*0.01,0.],["XXII",0.2,0.]],
            "pool":[[["YIII",0.,1.]],[["IYII",0.,1.]],[["IIYI",0.,1.]]],"composition":[[group+1,2]]}));
        for state in 0..2 {
            for operator in 0..3 {
                let energy = -0.01 * (operator as f64 + 1.);
                records.push(json!({"format":"mandacaru-search-edit","version":1,"move":"insert",
                "problem_id":identity,"source":[],"source_parameters":[],"source_energy":state as f64*0.01,
                "source_gradients":[0.1,0.2,0.3],"operator":operator,"delta_energy":energy,
                "energy":state as f64*0.01+energy}));
            }
        }
    }
    json!({"problems":problems,"records":records}).to_string()
}

#[test]
fn likelihood_adjoint_and_rank_ties_match_independent_values() {
    let scores: [f64; 3] = [0.2, -0.4, 1.2];
    let targets: [f64; 3] = [-1., 0.1, -0.5];
    let (_, gradient) = training::first_choice(&scores, &targets, 0.3).unwrap();
    for index in 0..3 {
        let mut plus = scores;
        let mut minus = scores;
        plus[index] += 1e-6;
        minus[index] -= 1e-6;
        let expected = (training::first_choice(&plus, &targets, 0.3).unwrap().0
            - training::first_choice(&minus, &targets, 0.3).unwrap().0)
            / 2e-6;
        assert!((gradient[index] - expected).abs() < 1e-9);
    }
    assert!(
        (training::spearman::<f64>(&[1., 1., 3., 4.], &[4., 3., 2., 1.]).unwrap()
            + 0.9486832980505138)
            .abs()
            < 1e-12
    );
    assert!(training::spearman::<f64>(&[1.; 3], &[1., 2., 3.]).is_none());
    assert!(training::first_choice(&[f64::NAN], &[1.], 1.).is_err());
}

#[test]
fn native_training_lowers_observed_loss_preserves_archives_and_releases_every_budget() {
    let context = Context::new(Some(1), 64 << 20).unwrap();
    {
        let data = Dataset::<f64>::from_json(&context, &observations(), "molecule").unwrap();
        assert_eq!(data.groups.len(), 3);
        assert_eq!(data.states.len(), 6);
        let states: Vec<_> = data.states.iter().collect();
        let mut options = Options::<f64> {
            epochs: 1,
            min_steps: 0,
            batch: 6,
            ..Default::default()
        };
        let initial = training::train(&context, &[], &options).unwrap();
        let targets: Vec<_> = states
            .iter()
            .flat_map(|s| s.targets.iter().copied())
            .collect();
        let mean = targets.iter().sum::<f64>() / targets.len() as f64;
        let target_scale =
            (targets.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / targets.len() as f64).sqrt()
                * options.label_temperature;
        let loss = |model: &Model| {
            states
                .iter()
                .map(|s| {
                    let scores = model.scores(&context, &s.graph, &s.rows).unwrap();
                    training::first_choice(&scores, &s.targets, target_scale)
                        .unwrap()
                        .0
                })
                .sum::<f64>()
                / states.len() as f64
        };
        options.min_steps = 30;
        let model = training::train(&context, &states, &options).unwrap();
        let mut baseline = model.as_json();
        baseline["weights"] = initial.parameters.as_ref().unwrap().as_json();
        let baseline = Model::from_json(&context, &baseline.to_string()).unwrap();
        let before = loss(&baseline);
        assert!(loss(&model) < before - 0.05, "{} vs {before}", loss(&model));
        let restored = Model::from_json(&context, &model.as_json().to_string()).unwrap();
        assert!((loss(&model) - loss(&restored)).abs() < 1e-14);
        let mut corrupt = model.as_json();
        corrupt["std"][0] = json!(0.);
        assert!(Model::<f64>::from_json(&context, &corrupt.to_string()).is_err());
        options.min_steps = 1;
        options.fractions = vec![1.];
        let validated = training::fit(&context, &data, &options).unwrap();
        // The synthetic gradient already ranks every observed decrease
        // perfectly. A learned model must not claim it beat that baseline.
        assert!(!validated.ready);
        assert_eq!(validated.report["held_out_groups"], 3);
        assert_eq!(
            validated.report["curve"][0]["folds"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            validated.report["curve"][0]["within_state"]["gradient"]["spearman"],
            1.
        );
        let empty =
            Dataset::<f64>::from_json(&context, r#"{"problems":{},"records":[]}"#, "molecule")
                .unwrap();
        let model = training::fit(&context, &empty, &options).unwrap();
        assert!(!model.ready);
        assert!(model.report["reason"]
            .as_str()
            .unwrap()
            .contains("0 groups"));
    }
    assert_eq!(context.memory_used(), 0);
    // Construction also fails safely before an oversized training tape.
    let small = Context::new(Some(1), 1024).unwrap();
    assert!(Dataset::<f64>::from_json(&small, &observations(), "molecule").is_err());
    assert_eq!(small.memory_used(), 0);
}

#[test]
fn both_kinds_are_assessed_and_the_ranker_draws_from_its_own_scores() {
    use mandacaru_quantum::search::learning::training::Kind;
    let context = Context::new(Some(1), 256 << 20).unwrap();
    let data = Dataset::<f64>::from_json(&context, &observations(), "molecule").unwrap();
    let options = Options::<f64> {
        kinds: vec![Kind::Ranker, Kind::Graph],
        min_steps: 1,
        epochs: 1,
        fractions: vec![1.],
        ..Default::default()
    };
    let model = training::fit(&context, &data, &options).unwrap();
    // The synthetic gradient ranks every decrease perfectly: neither kind can beat it, so the model
    // keeps the last kind named, holds both predictors, and is not ready.
    assert!(!model.ready);
    assert_eq!(model.kind, Kind::Graph);
    assert!(model.ranker.is_some() && model.parameters.is_some());
    let within = &model.report["curve"][0]["within_state"];
    assert!(
        within["ranker"]["spearman"].is_number() && within["graph"]["spearman"].is_number(),
        "{within}"
    );
    assert_eq!(model.report["kinds"], json!(["ranker", "graph"]));
    // A ranker model round-trips and scores with the ranker alone.
    let mut ranker = model;
    ranker.kind = Kind::Ranker;
    let restored = Model::from_json(&context, &ranker.as_json().to_string()).unwrap();
    assert_eq!(restored.kind, Kind::Ranker);
    assert_eq!(restored.ranker, ranker.ranker);
    let state = &data.states[0];
    let scores = restored
        .scores(&context, &state.graph, &state.rows)
        .unwrap();
    let r = restored.ranker.as_ref().unwrap();
    for (row, score) in (0..state.rows.descriptors.nrows()).zip(&scores) {
        let x: [f64; 9] = std::array::from_fn(|c| state.rows.descriptors[(row, c)]);
        assert_eq!(*score, r.score(&x));
    }
    // A ranker-only fit holds no network, and its file says so.
    let only = training::fit(
        &context,
        &data,
        &Options {
            kinds: vec![Kind::Ranker],
            ..options.clone()
        },
    )
    .unwrap();
    assert!(only.parameters.is_none() && only.as_json().get("weights").is_none());
    let mut missing = only.as_json();
    missing["kind"] = json!("graph");
    assert!(Model::<f64>::from_json(&context, &missing.to_string()).is_err());
    assert!(training::fit(
        &context,
        &data,
        &Options {
            kinds: vec![],
            ..options.clone()
        }
    )
    .is_err());
    drop((ranker, restored, only, data));
    assert_eq!(context.memory_used(), 0);
}

#[test]
fn the_gradient_teaches_only_the_first_stage_of_training() {
    use mandacaru_quantum::{
        search::learning::training::first_choice, search::learning::training::softmax,
        search::learning::training::taught_choice, search::learning::training::teacher_weight,
    };
    // The weight starts at `mixing` and reaches zero at the fraction of the steps, then stays there.
    assert_eq!(teacher_weight(0.3, 0.2, 0, 100), 0.3);
    assert!((teacher_weight::<f64>(0.3, 0.2, 10, 100) - 0.15).abs() < 1e-15);
    assert_eq!(teacher_weight(0.3, 0.2, 20, 100), 0.);
    assert_eq!(teacher_weight(0.3, 0.2, 99, 100), 0.);
    let (scores, targets, teacher): ([f64; 3], [f64; 3], [f64; 3]) =
        ([0.2, -0.4, 1.1], [0.5, -0.2, 0.1], [0.6, 0.3, 0.1]);
    // Weight zero is the observed likelihood; weight one has the teacher as its target.
    assert_eq!(
        taught_choice(&scores, &targets, 0.7, &teacher, 0.).unwrap(),
        first_choice(&scores, &targets, 0.7).unwrap()
    );
    let (_, adjoint) = taught_choice(&scores, &targets, 0.7, &teacher, 1.).unwrap();
    let p = softmax(&scores);
    for i in 0..3 {
        assert!((adjoint[i] - (p[i] - teacher[i])).abs() < 1e-15);
    }
    // The adjoint is the derivative of the blended loss.
    let loss = |s: &[f64]| taught_choice(s, &targets, 0.7, &teacher, 0.4).unwrap().0;
    let (_, adjoint) = taught_choice(&scores, &targets, 0.7, &teacher, 0.4).unwrap();
    for i in 0..3 {
        let (mut up, mut down) = (scores, scores);
        up[i] += 1e-6;
        down[i] -= 1e-6;
        assert!(((loss(&up) - loss(&down)) / 2e-6 - adjoint[i]).abs() < 1e-8);
    }
}

#[test]
fn edit_dataset_ingests_insert_delete_and_replace_with_optional_curvatures() {
    use mandacaru_quantum::{
        search::learning::data::EditDataset, search::learning::data::EditKind,
    };

    let context = Context::new(Some(1), 64 << 20).unwrap();
    let problem = json!({
        "format": "mandacaru-search-problem",
        "version": 1,
        "num_qubits": 4,
        "spatial_orbitals": 2,
        "num_particles": [1, 0],
        "mapping": "jordan_wigner",
        "hamiltonian": [["ZIII", 0.3, 0.], ["XXII", 0.2, 0.]],
        "pool": [[["YIII", 0., 1.]], [["IYII", 0., 1.]], [["IIYI", 0., 1.]]],
        "composition": [[1, 2]],
    });
    let records = json!([
        {"format": "mandacaru-search-edit", "version": 1, "move": "insert", "position": 0, "operator": 0,
         "problem_id": "p0", "source": [], "source_parameters": [], "source_energy": 0.0,
         "source_gradients": [0.1, 0.2, 0.3], "source_curvatures": [-0.5, -0.4, -0.3],
         "delta_energy": -0.02, "energy": -0.02},
        {"format": "mandacaru-search-edit", "version": 1, "move": "insert", "position": 0, "operator": 1,
         "problem_id": "p0", "source": [], "source_parameters": [], "source_energy": 0.0,
         "source_gradients": [0.1, 0.2, 0.3], "source_curvatures": [-0.5, -0.4, -0.3],
         "delta_energy": -0.01, "energy": -0.01},
        {"format": "mandacaru-search-edit", "version": 1, "move": "delete", "position": 0, "operator": null,
         "problem_id": "p0", "source": [0, 1], "source_parameters": [0.1, 0.2], "source_energy": -0.05,
         "source_gradients": [0.05, 0.1, 0.2], "delta_energy": 0.01, "energy": -0.04},
        {"format": "mandacaru-search-edit", "version": 1, "move": "delete", "position": 1, "operator": null,
         "problem_id": "p0", "source": [0, 1], "source_parameters": [0.1, 0.2], "source_energy": -0.05,
         "source_gradients": [0.05, 0.1, 0.2], "delta_energy": 0.02, "energy": -0.03},
        {"format": "mandacaru-search-edit", "version": 1, "move": "replace", "position": 0, "operator": 2,
         "problem_id": "p0", "source": [0], "source_parameters": [0.1], "source_energy": -0.02,
         "source_gradients": [0.05, 0.1, 0.2], "delta_energy": -0.03, "energy": -0.05},
        {"format": "mandacaru-search-edit", "version": 1, "move": "replace", "position": 0, "operator": 1,
         "problem_id": "p0", "source": [0], "source_parameters": [0.1], "source_energy": -0.02,
         "source_gradients": [0.05, 0.1, 0.2], "delta_energy": -0.01, "energy": -0.03},
    ]);
    let payload = json!({"problems": {"p0": problem}, "records": records}).to_string();
    let dataset = EditDataset::<f64>::from_json(
        &context,
        &payload,
        "molecule",
        &[EditKind::Insert, EditKind::Delete, EditKind::Replace],
    )
    .unwrap();
    assert_eq!(dataset.counts, [2, 2, 2]);
    assert_eq!(dataset.states.len(), 3);
    assert!(dataset
        .states
        .iter()
        .find(|s| s.kind == EditKind::Insert)
        .unwrap()
        .curvatures
        .is_some());
    assert_eq!(
        dataset
            .states
            .iter()
            .find(|s| s.kind == EditKind::Delete)
            .unwrap()
            .rows
            .operators,
        vec![0, 1]
    );
}

#[test]
fn fit_edit_model_fits_insert_delete_and_replace_heads() {
    use mandacaru_quantum::{
        search::learning::data::EditDataset, search::learning::data::EditKind,
        search::learning::training::fit_edit_model,
    };

    let context = Context::new(Some(1), 64 << 20).unwrap();
    let problem = json!({
        "format": "mandacaru-search-problem",
        "version": 1,
        "num_qubits": 4,
        "spatial_orbitals": 2,
        "num_particles": [1, 0],
        "mapping": "jordan_wigner",
        "hamiltonian": [["ZIII", 0.3, 0.], ["XXII", 0.2, 0.]],
        "pool": [[["YIII", 0., 1.]], [["IYII", 0., 1.]], [["IIYI", 0., 1.]]],
        "composition": [[1, 2]],
    });
    let records = json!([
        {"format": "mandacaru-search-edit", "version": 1, "move": "insert", "position": 0, "operator": 0,
         "problem_id": "p0", "source": [], "source_parameters": [], "source_energy": 0.0,
         "source_gradients": [0.4, 0.1, 0.05], "source_curvatures": [-0.8, -0.2, -0.1],
         "delta_energy": -0.04, "energy": -0.04},
        {"format": "mandacaru-search-edit", "version": 1, "move": "insert", "position": 0, "operator": 1,
         "problem_id": "p0", "source": [], "source_parameters": [], "source_energy": 0.0,
         "source_gradients": [0.4, 0.1, 0.05], "source_curvatures": [-0.8, -0.2, -0.1],
         "delta_energy": -0.01, "energy": -0.01},
        {"format": "mandacaru-search-edit", "version": 1, "move": "delete", "position": 0, "operator": null,
         "problem_id": "p0", "source": [0, 1], "source_parameters": [0.1, 0.2], "source_energy": -0.05,
         "source_gradients": [0.05, 0.1, 0.2], "delta_energy": 0.005, "energy": -0.045},
        {"format": "mandacaru-search-edit", "version": 1, "move": "delete", "position": 1, "operator": null,
         "problem_id": "p0", "source": [0, 1], "source_parameters": [0.1, 0.2], "source_energy": -0.05,
         "source_gradients": [0.05, 0.1, 0.2], "delta_energy": 0.03, "energy": -0.02},
        {"format": "mandacaru-search-edit", "version": 1, "move": "replace", "position": 0, "operator": 2,
         "problem_id": "p0", "source": [0], "source_parameters": [0.1], "source_energy": -0.02,
         "source_gradients": [0.05, 0.1, 0.4], "delta_energy": -0.03, "energy": -0.05},
        {"format": "mandacaru-search-edit", "version": 1, "move": "replace", "position": 0, "operator": 1,
         "problem_id": "p0", "source": [0], "source_parameters": [0.1], "source_energy": -0.02,
         "source_gradients": [0.05, 0.1, 0.4], "delta_energy": -0.01, "energy": -0.03},
    ]);
    let payload = json!({"problems": {"p0": problem}, "records": records}).to_string();
    let dataset = EditDataset::<f64>::from_json(
        &context,
        &payload,
        "molecule",
        &[EditKind::Insert, EditKind::Delete, EditKind::Replace],
    )
    .unwrap();
    let model = fit_edit_model(&dataset, 1e-2).unwrap();
    assert!(model.insert.is_some());
    assert!(model.delete.is_some());
    assert!(model.replace.is_some());
    for state in &dataset.states {
        let scores = model.score(state).unwrap();
        assert_eq!(scores.len(), state.targets.len());
        assert!(scores.iter().all(|v| v.is_finite()));
        // Lower target (larger energy decrease) must get higher predicted score.
        if state.targets[0] < state.targets[1] {
            assert!(scores[0] > scores[1]);
        } else {
            assert!(scores[1] > scores[0]);
        }
    }
    let fitted: serde_json::Value = serde_json::from_str(
        &mandacaru_quantum::search::learning::training::fit_edit_json(
            &context,
            &payload,
            "molecule",
            1e-2,
            &[EditKind::Insert, EditKind::Delete, EditKind::Replace],
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(fitted["format"], "mandacaru-edit-proposal-model");
    assert_eq!(fitted["features"], 12);
    assert_eq!(
        fitted["counts"],
        json!({"insert": 2, "delete": 2, "replace": 2})
    );
    assert!(fitted["insert"]["weights"].as_array().unwrap().len() == 12);
    assert!(fitted["delete"]["weights"].as_array().unwrap().len() == 12);
    assert!(fitted["replace"]["weights"].as_array().unwrap().len() == 12);
}

/// Every number of a model file under `value` (the arrays and scalars the model holds).
fn model_numbers(value: &serde_json::Value, out: &mut Vec<f64>) {
    match value {
        serde_json::Value::Number(n) => out.extend(n.as_f64()),
        serde_json::Value::Array(items) => items.iter().for_each(|v| model_numbers(v, out)),
        serde_json::Value::Object(map) => map
            .iter()
            .filter(|(key, _)| {
                !["report", "format", "version", "rows", "columns", "pairs"].contains(&key.as_str())
            })
            .for_each(|(_, v)| model_numbers(v, out)),
        _ => {}
    }
}

#[test]
fn float32_training_runs_in_float32_and_stores_a_float32_model() {
    use mandacaru_quantum::search::learning::training::Kind;
    let context = Context::new(Some(1), 256 << 20).unwrap();
    let wide = Dataset::<f64>::from_json(&context, &observations(), "molecule").unwrap();
    let narrow = Dataset::<f32>::from_json(&context, &observations(), "molecule").unwrap();
    let settings = |kinds: Vec<Kind>| (kinds, 30usize);
    let (kinds, steps) = settings(vec![Kind::Ranker, Kind::Graph]);
    let options64 = Options::<f64> {
        epochs: 1,
        min_steps: steps,
        batch: 6,
        kinds: kinds.clone(),
        ..Default::default()
    };
    let options32 = Options::<f32> {
        epochs: 1,
        min_steps: steps,
        batch: 6,
        kinds,
        ..Default::default()
    };
    let states64: Vec<_> = wide.states.iter().collect();
    let states32: Vec<_> = narrow.states.iter().collect();
    let model64 = training::train(&context, &states64, &options64).unwrap();
    let model32 = training::train(&context, &states32, &options32).unwrap();
    // The recorded numbers entered once: the float32 targets are the rounded float64 ones.
    for (a, b) in wide.states.iter().zip(&narrow.states) {
        for (x, y) in a.targets.iter().zip(&b.targets) {
            assert!(
                (x - f64::from(*y)).abs() <= 1e-7 * x.abs().max(1e-3),
                "{x} vs {y}"
            );
        }
    }
    // The weights are float32 numbers that moved by the training (not the float64 result rounded).
    let weights32 = model32.parameters.as_ref().unwrap();
    let weights64 = model64.parameters.as_ref().unwrap();
    let (mut moved, mut difference, mut scale) = (0usize, 0f64, 0f64);
    for (name, w) in &weights32.values {
        for (a, b) in w.iter().zip(weights64.values[name].iter()) {
            let (a, b) = (f64::from(*a), *b);
            difference = difference.max((a - b).abs());
            scale = scale.max(b.abs());
            moved += usize::from((a - b).abs() > 0. && (a as f32) as f64 == a);
        }
    }
    eprintln!("float32 training: largest weight difference {difference:.3e} of scale {scale:.3e}");
    assert!(moved > 0 && difference > 0.);
    // Thirty Adam steps amplify the float32 rounding of the network (measured 1.3e-2 of the
    // largest weight): the weights agree to 4% of their scale, the loss they reach much closer.
    assert!(difference <= 0.04 * scale, "{difference} vs scale {scale}");
    // The loss of each trained model on the data, formed in its own precision.
    let loss64 = |model: &Model<f64>| {
        states64
            .iter()
            .map(|s| {
                let scores = model.scores(&context, &s.graph, &s.rows).unwrap();
                training::first_choice(&scores, &s.targets, 0.3).unwrap().0
            })
            .sum::<f64>()
            / states64.len() as f64
    };
    let loss32 = |model: &Model<f32>| {
        states32
            .iter()
            .map(|s| {
                let scores = model.scores(&context, &s.graph, &s.rows).unwrap();
                training::first_choice(&scores, &s.targets, 0.3).unwrap().0
            })
            .sum::<f32>()
            / states32.len() as f32
    };
    let (l64, l32) = (loss64(&model64), loss32(&model32));
    eprintln!(
        "float32 training: loss {l32:.6} against float64 {l64:.6} ({:.3e})",
        (f64::from(l32) - l64).abs()
    );
    // Measured 3.7e-6, about 31 float32 epsilons.
    let loss_bound = 256. * f64::from(f32::EPSILON);
    assert!((f64::from(l32) - l64).abs() <= loss_bound, "{l32} vs {l64}");
    // The model file holds float32 numbers: each is exactly its own float32 rounding, and reading
    // the file at either precision returns the same weights.
    let file = model32.as_json();
    let mut numbers = Vec::new();
    model_numbers(&file, &mut numbers);
    assert!(numbers.len() > 1000);
    assert!(numbers.iter().all(|v| f64::from(*v as f32) == *v));
    let text = file.to_string();
    let again = Model::<f32>::from_json(&context, &text).unwrap();
    assert_eq!(again.as_json(), file);
    let widened = Model::<f64>::from_json(&context, &text).unwrap();
    let (a, b) = (
        again.parameters.as_ref().unwrap(),
        widened.parameters.as_ref().unwrap(),
    );
    assert!(a.values.iter().all(|(name, w)| w
        .iter()
        .zip(b.values[name].iter())
        .all(|(x, y)| f64::from(*x) == *y)));
    // The ranker is fitted in float32 as well.
    let ranker64 = training::ranker(&states64, 1e-2).unwrap().unwrap();
    let ranker32 = training::ranker(&states32, 1e-2).unwrap().unwrap();
    let gap = ranker32
        .weights
        .iter()
        .zip(&ranker64.weights)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0., f64::max);
    eprintln!("float32 ranker: largest weight difference {gap:.3e}");
    // Measured 1.4e-6, about 11 float32 epsilons.
    assert!(gap <= 64. * f64::from(f32::EPSILON), "{gap}");
    // The whole fit (held-out assessment, readiness, report) at float32 returns a float32 file.
    let fitted = training::fit_json(
        &context,
        &observations(),
        "molecule",
        &Options::<f32> {
            epochs: 1,
            min_steps: 3,
            batch: 6,
            fractions: vec![1.],
            kinds: vec![Kind::Ranker, Kind::Graph],
            ..Default::default()
        },
    )
    .unwrap();
    let fitted: serde_json::Value = serde_json::from_str(&fitted).unwrap();
    let mut numbers = Vec::new();
    model_numbers(&fitted, &mut numbers);
    assert!(numbers.iter().all(|v| f64::from(*v as f32) == *v));
    drop((model32, model64, again, widened));
}
