//! The one-center screened terms of the periodic hybrid in float32 (the sphere model is generic
//! over the scalar of the crystal, its float64 tables rounded once): the collinear and spinor
//! models, fed the float32 rounding of a float64 projected density, give the float64 energy and
//! operators to float32 accuracy. Each case prints its measured difference; the bounds sit above
//! the measured values.
//!
//! Reads the shipped library: `MANDACARU_PAW_PATH`; a missing one fails the tests.
use crate::periodic_screened_onecenter_support;

use mandacaru_math::{Context, C64};
use mandacaru_paw::onecenter::Basis;
use mandacaru_periodic::{
    screened_augmentation::OneCenter, screened_onecenter::Species, screened_onecenter::Sphere,
    screened_onecenter::SphereModel,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use periodic_screened_onecenter_support::*;

/// Energy and operator entries, float32 against float64 on the shipped silicon sphere, relative to
/// the energy and to the largest operator entry (the test densities are large, so the terms are
/// of the order of 10 and 1000 Hartree). Measured relative differences (restricted, unrestricted,
/// spinor): energy 4.4e-8, 4.5e-6, 1.7e-6; operator 1.9e-8, 7.1e-7, 1.0e-5. The unrestricted pair
/// and the spinor carry the spin-scaling remainder, a difference of radial integrals that loses
/// the most digits.
const ENERGY: f64 = 1e-5;
const OPERATOR: f64 = 2e-5;

fn model(ctx: &Context) -> (SphereModel, usize) {
    let (atom, projectors) = terms(ctx, "lda-sr", "Si", Basis::Raw);
    let n = projectors.len();
    let model = SphereModel::new(
        vec![Species::new(atom, &projectors)],
        vec![Sphere {
            offset: 0,
            species: 0,
        }],
        n,
        FRACTION,
    )
    .unwrap();
    (model, n)
}

fn narrow(m: &Matrix) -> DMatrix<Complex<f32>> {
    m.map(|z| Complex::new(z.re as f32, z.im as f32))
}

/// The largest entry difference of the operators and the largest float64 entry.
fn worst(wide: &[Matrix], narrow: &[DMatrix<Complex<f32>>]) -> (f64, f64) {
    let difference = wide
        .iter()
        .zip(narrow)
        .flat_map(|(a, b)| {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - C64::new(y.re as f64, y.im as f64)).norm())
        })
        .fold(0., f64::max);
    let size = wide
        .iter()
        .flat_map(|m| m.iter().map(|z| z.norm()))
        .fold(0., f64::max);
    (difference, size)
}

#[test]
fn the_float32_one_center_terms_follow_the_float64_ones() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let (model, n) = model(&ctx);

    // A restricted density and an unrestricted pair (the spin remainder is active for the pair).
    let up = density(n, 0.1, 1.1);
    let down = density(n, 0.9, 0.7);
    let mut cases = Vec::new();
    for densities in [vec![up.clone() * C64::new(2., 0.)], vec![up, down]] {
        let wide = model.collinear(&ctx, &densities).unwrap();
        let small: Vec<_> = densities.iter().map(narrow).collect();
        let low = model.collinear(&ctx, &small).unwrap();
        let (difference, size) = worst(&wide.operators, &low.operators);
        cases.push((
            format!("collinear x{}", densities.len()),
            (wide.energy, (wide.energy - f64::from(low.energy)).abs()),
            (size, difference),
        ));
    }

    // A spinor density with all four blocks populated (the vector remainder is active).
    let whole = density(2 * n, 0.3, 1.4);
    let wide = model.spinor(&ctx, &whole).unwrap();
    let low = model.spinor(&ctx, &narrow(&whole)).unwrap();
    let (difference, size) = worst(&wide.operators, &low.operators);
    cases.push((
        "spinor".to_string(),
        (wide.energy, (wide.energy - f64::from(low.energy)).abs()),
        (size, difference),
    ));

    for (label, (energy, energy_error), (size, operator_error)) in &cases {
        let (energy_relative, operator_relative) =
            (energy_error / energy.abs(), operator_error / size);
        println!(
            "one-center float32 against float64, {label}: energy {energy:.6e} Ha off by \
             {energy_error:.3e} ({energy_relative:.3e} relative), operator (largest entry \
             {size:.3e} Ha) off by {operator_error:.3e} ({operator_relative:.3e} relative)"
        );
        assert!(
            energy_relative < ENERGY,
            "{label}: energy differs by {energy_relative:e} relative"
        );
        assert!(
            operator_relative < OPERATOR,
            "{label}: operator differs by {operator_relative:e} relative"
        );
    }
}

/// The screened hybrid terms of a species formed in float32 (`screened_hybrid_in::<f32>`: pair
/// tables, long-range kernel, eigenproblem of the pair tensor, frozen exchange, core-valence
/// exchange and polarization tables) against the float64 ones, relative to the largest entry of
/// each table. Measured, oxygen (dual, raw) and copper (raw): potential `V` 1.1e-6, 3.0e-5,
/// 1.5e-4; core exchange 8.3e-8, 6.9e-8, 2.7e-8; constant 3.6e-7, 7.7e-6, 4.2e-5; largest weight
/// 2.1e-7, 1.1e-5, 3.6e-6. The bounds sit above these values.
const POTENTIAL: f64 = 1e-4;
/// Copper's raw projector basis is rank deficient: a reference wave that diverges in the tail
/// times an occupation at the rounding of zero. float32 keeps 94 of float64's 138 factors there.
const POTENTIAL_COPPER: f64 = 5e-4;
const CORE: f64 = 1e-4;
/// The same rank deficiency puts 1e14 to 1e22 Ha into each side's radial integral, so float64's
/// own copper constant is not resolved.
const CONSTANT_COPPER: f64 = 4e-3;
const CONSTANT: f64 = 3e-5;
const WEIGHT: f64 = 1e-3;

#[test]
fn the_float32_screened_hybrid_terms_of_a_species_follow_the_float64_ones() {
    use mandacaru_paw::{
        pair_tables::layout,
        screened_atom::{screened_hybrid, screened_hybrid_in},
        species_tables::SpeciesTables,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let relative = |x: &DMatrix<f64>, y: &DMatrix<f64>| {
        (x - y).iter().fold(0f64, |m, v| m.max(v.abs()))
            / y.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()))
    };
    for (symbol, basis) in [("O", Basis::Dual), ("O", Basis::Raw), ("Cu", Basis::Raw)] {
        let record = read(&ctx, "pbe-sr", symbol);
        let tables = SpeciesTables::from_record(&ctx, &record, basis).unwrap();
        let view = tables.view();
        let projectors = layout(&view);
        let wide = screened_hybrid(&ctx, &view, &projectors, OMEGA, FRACTION).unwrap();
        let low = screened_hybrid_in::<f32>(&ctx, &view, &projectors, OMEGA, FRACTION).unwrap();
        let potential = relative(&low.v, &wide.v);
        let core = relative(&low.core_exchange, &wide.core_exchange);
        let constant = (low.constant - wide.constant).abs() / wide.constant.abs();
        let weight = (low.weights[0] - wide.weights[0]).abs() / wide.weights[0].abs();
        // Every float32 number is an exact float32 value (the tables are stored widened).
        assert!(low.v.iter().all(|x| f64::from(*x as f32) == *x), "{symbol}");
        println!(
            "{symbol} {}: V {potential:.2e}, core exchange {core:.2e}, constant {constant:.2e}, \
             largest weight {weight:.2e}, factors {} against {}",
            if matches!(basis, Basis::Raw) {
                "raw"
            } else {
                "dual"
            },
            low.factors.len(),
            wide.factors.len()
        );
        let bound = if symbol == "Cu" {
            POTENTIAL_COPPER
        } else {
            POTENTIAL
        };
        assert!(potential < bound, "{symbol}: V off by {potential:e}");
        assert!(core < CORE, "{symbol}: core exchange off by {core:e}");
        assert!(
            constant
                < if symbol == "Cu" {
                    CONSTANT_COPPER
                } else {
                    CONSTANT
                },
            "{symbol}: constant off by {constant:e}"
        );
        assert!(weight < WEIGHT, "{symbol}: weight off by {weight:e}");
    }
}
