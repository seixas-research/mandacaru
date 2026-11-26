//! The initial moment of an atom in a periodic request: a number is a moment along `+z` (signed), a
//! vector of three is a moment of its length along its direction (a vector along `z` being the number
//! `m_z`), and anything else is refused before a dataset is read.
use mandacaru_periodic::{setup::parse_directions_json, setup::parse_input_json};
use serde_json::{json, Value};

fn request(moments: &[Value]) -> Value {
    let atoms: Vec<Value> = moments
        .iter()
        .map(|m| json!({"species": 0, "symbol": "H", "fractional": [0., 0., 0.], "moment": m}))
        .collect();
    json!({"lattice": [6.,0.,0., 0.,6.,0., 0.,0.,6.],
           "grid_shape": [8,8,8], "atoms": atoms,
           "kpoints": [{"fractional": [0.,0.,0.], "weight": 1.}]})
}

#[test]
fn a_vector_moment_is_its_length_and_its_direction() {
    let raw = request(&[
        json!(-2.),
        json!([0., 0., -2.]),
        json!([1., 2., 2.]),
        json!([0., 0., 0.]),
    ]);
    let input = parse_input_json(&raw).unwrap();
    let moments: Vec<f64> = input.atoms.iter().map(|a| a.moment).collect();
    assert_eq!(moments, [-2., -2., 3., 0.]);
    let directions = parse_directions_json(&raw).unwrap();
    assert_eq!(directions[0], [0., 0., 1.]);
    assert_eq!(directions[1], [0., 0., 1.]);
    assert_eq!(directions[3], [0., 0., 1.]);
    for (got, want) in directions[2].iter().zip([1. / 3., 2. / 3., 2. / 3.]) {
        assert!((got - want).abs() < 1e-15, "{directions:?}");
    }
}

#[test]
fn a_malformed_moment_is_an_error() {
    for bad in [
        json!([1., 2.]),
        json!([1., 2., 3., 4.]),
        json!("up"),
        json!([1., "x", 0.]),
        json!(null),
    ] {
        let raw = request(std::slice::from_ref(&bad));
        assert!(parse_input_json(&raw).is_err(), "{bad} must be refused");
    }
}
