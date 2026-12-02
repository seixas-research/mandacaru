//! Shared by the `periodic_response*` tests: a snapshot that carries its own `setup` block (the
//! crystal the Rust setup builds in the test, saved and read back as JSON), solved at the SCF
//! tolerances of a derivative gate, and the pair of one crystal on the whole mesh and on the mesh
//! its space group reduces.
#![allow(dead_code)]

use crate::periodic_gradient_crystals_support::{spec_of, support};
use mandacaru_math::Context;
use mandacaru_periodic::{
    screened_exchange::ExxDivTreatment, spectrum::Smearing, Crystal, Options, PeriodicResult,
};
use nalgebra::{Matrix3, Vector3};
use serde_json::{json, Value};

/// The tolerances of the SCFs a force or a stress is read from.
pub fn scf_options() -> Value {
    json!({
        "max_iterations": 200,
        "tolerance": 1e-11,
        "density_tolerance": 1e-9,
        "width_ha": 0.001,
        "mixing": 0.25,
        "history": 7,
    })
}

/// A force case: the options of its SCF and the snapshot of its crystal with the `setup` block.
pub struct ForceCase {
    pub manifest: Value,
    pub snapshot: Value,
}

impl ForceCase {
    pub fn load(case: &str) -> Self {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let crystal = spec_of(case).crystal(&ctx);
        Self {
            manifest: json!({"scf": scf_options()}),
            snapshot: support::snapshot_json(&crystal),
        }
    }
}

/// The SCF options of a manifest's `scf` object.
pub fn options_of(scf: &Value) -> Options {
    let exxdiv = match scf["exxdiv_treatment"].as_str() {
        Some(name) => ExxDivTreatment::parse(name).unwrap(),
        None => ExxDivTreatment::None,
    };
    Options {
        max_iterations: scf["max_iterations"].as_u64().unwrap() as usize,
        tolerance: scf["tolerance"].as_f64().unwrap(),
        density_tolerance: scf["density_tolerance"].as_f64().unwrap(),
        smearing: Smearing::FermiDirac,
        width: scf["width_ha"].as_f64().unwrap(),
        mixing: scf["mixing"].as_f64().unwrap_or(0.25),
        history: scf["history"].as_u64().unwrap_or(7) as usize,
        exxdiv_treatment: exxdiv,
        ..Options::default()
    }
}

/// The crystal of `snapshot`, solved with the options of `manifest["scf"]`.
pub fn solve_snapshot(snapshot: &Value, manifest: &Value) -> (Crystal, PeriodicResult) {
    solve_at(snapshot, manifest, 1, None)
}

/// [`solve_snapshot`] on `threads` threads and, with `tight`, at the tolerances of the stress
/// tests' reference state (`1e-13` Ha, `1e-11` in the density): a force or a stress is first
/// order in the SCF residual, so two SCFs that are compared are solved well below the gate.
pub fn solve_at(
    snapshot: &Value,
    manifest: &Value,
    threads: usize,
    tight: Option<(f64, f64)>,
) -> (Crystal, PeriodicResult) {
    let ctx = Context::new(Some(threads), 1 << 30).unwrap();
    let crystal = Crystal::from_json(&ctx, &snapshot.to_string()).unwrap();
    let mut options = options_of(&manifest["scf"]);
    if let Some((energy, density)) = tight {
        options.tolerance = energy;
        options.density_tolerance = density;
    }
    let result = crystal.solve(&options).unwrap();
    assert!(result.converged, "the SCF must converge");
    (crystal, result)
}

/// A crystal built twice by the setup: the whole mesh and the mesh reduced by its space group,
/// both with their `setup` block.
pub struct Pair {
    pub manifest: Value,
    pub full: Value,
    pub reduced: Value,
}

impl Pair {
    /// `al_prim` (fcc Al), `si111` and `si110` (diamond Si with the second atom displaced along
    /// the cubic [111] or [110] axis, which keeps a subgroup of the cell's operations).
    pub fn load(case: &str) -> Self {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let spec = Self::spec(case);
        let build = |spec: &support::Spec| support::snapshot_json(&spec.crystal(&ctx));
        Self {
            manifest: json!({"scf": scf_options()}),
            full: build(&support::Spec {
                reduce: false,
                ..spec.clone()
            }),
            reduced: build(&support::Spec {
                reduce: true,
                ..spec
            }),
        }
    }

    /// The snapshot of the reduced mesh alone.
    pub fn reduced(case: &str) -> Value {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let spec = support::Spec {
            reduce: true,
            ..Self::spec(case)
        };
        support::snapshot_json(&spec.crystal(&ctx))
    }

    fn spec(case: &str) -> support::Spec {
        match case {
            "al_prim" => {
                let mut al = support::silicon();
                al.symbols = vec!["Al"];
                al.fractional = vec![[0.; 3]];
                al.moments = vec![0.];
                let a = 4.05 / 0.529177210903 / 2.;
                al.lattice = Matrix3::from_columns(&[
                    Vector3::new(0., a, a),
                    Vector3::new(a, 0., a),
                    Vector3::new(a, a, 0.),
                ]);
                al.grid = [8, 8, 8];
                al
            }
            "si111" | "si110" => {
                let mut si = support::silicon();
                let direction = if case == "si111" {
                    Vector3::new(1., 1., 1.) / 3f64.sqrt()
                } else {
                    Vector3::new(1., 1., 0.) / 2f64.sqrt()
                };
                let shift = si.lattice.try_inverse().unwrap() * (0.25 * direction);
                for k in 0..3 {
                    si.fractional[1][k] += shift[k];
                }
                si
            }
            other => panic!("no symmetry pair named {other}"),
        }
    }
}

/// The largest of `values`, NaN when any is NaN: `f64::max` returns the other operand for a NaN, so a
/// fold with it lets a NaN miss pass every `miss < gate` that follows. Empty gives `0`.
pub fn worst(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0., |a, b| {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    })
}

/// A smooth field with no symmetry on a grid of `shape` (flat node order), shifted in its phases
/// by `shift` turns so that two of them are independent.
pub fn generic_field(shape: [usize; 3], shift: f64) -> Vec<f64> {
    (0..shape.iter().product::<usize>())
        .map(|flat| {
            let a = flat / (shape[1] * shape[2]);
            let (b, d) = (flat / shape[2] % shape[1], flat % shape[2]);
            let phase = |i: usize, size: usize, offset: f64| {
                2. * std::f64::consts::PI * (i as f64 / size as f64 + offset + shift)
            };
            phase(a, shape[0], 0.1).cos()
                + 0.7 * phase(b, shape[1], 0.3).sin()
                + 0.4 * (phase(d, shape[2], 0.2) + phase(a, shape[0], 0.)).cos()
                + 0.2 * phase(b, shape[1], 0.).cos() * phase(d, shape[2], 0.6).sin()
        })
        .collect()
}

/// The spectral gradient of the scalar `field` on the crystal's grid, `[axis][node]`: the library's
/// Bloch gradient of one real function at Gamma.
pub fn gradient(c: &Crystal, field: &[f64]) -> Vec<f64> {
    let samples: Vec<mandacaru_math::C64> = field
        .iter()
        .map(|&v| mandacaru_math::C64::new(v, 0.))
        .collect();
    mandacaru_periodic::fields::bloch_gradients(&c.context, &c.grid, [0.; 3], &samples, 1)
        .unwrap()
        .as_slice()
        .iter()
        .map(|v| v.re)
        .collect()
}
