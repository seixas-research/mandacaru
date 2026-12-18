//! The radial reciprocal tables of a PAW species (`mandacaru_paw::reciprocal_tables`): closed-form
//! transforms, Parseval's relation on a generated record, the zero short-range potential of a
//! table that is the Gaussian ion, the monotone weight above a wave vector, the refusal of a wave
//! vector beyond the table, and the report of `diagnose::reciprocal`.
//!
//! Every test builds its inputs itself (a generated hydrogen record, analytic functions).
use mandacaru_math::{units::ANGSTROM_TO_BOHR, Context};
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::{
    data::Species,
    diagnose::reciprocal::{species_report, TOLERANCES},
    generate::recipe::Recipe,
    local_split::{long_range_potential, short_range_potential, ION_WIDTH_PER_SPACING},
    reciprocal_tables::{Cutoff, ReciprocalTable, SpeciesTables, TableOptions},
};
use std::{f64::consts::PI, sync::OnceLock};

fn context() -> Context {
    Context::new(Some(2), 768 << 20).unwrap()
}

/// A uniform radial mesh `[0, last]` of `count` points.
fn mesh(count: usize, last: f64) -> Vec<f64> {
    (0..count)
        .map(|i| last * i as f64 / (count - 1) as f64)
        .collect()
}

/// The generated hydrogen species (raw projectors), built once.
fn hydrogen() -> &'static Species {
    static SPECIES: OnceLock<Species> = OnceLock::new();
    SPECIES.get_or_init(|| {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let recipe = Recipe::for_dataset("H", "lda", Treatment::Scalar).unwrap();
        let generated = mandacaru_paw::generate::generate(&ctx, &recipe).unwrap();
        Species::from_dataset(&ctx, &generated.dataset, true, false).unwrap()
    })
}

#[test]
fn a_gaussian_times_r_to_the_l_has_its_closed_form_transform() {
    let ctx = context();
    let a = 1.3;
    let r = mesh(7001, 14.);
    for l in 0..=2usize {
        let f: Vec<f64> = r
            .iter()
            .map(|x| x.powi(l as i32) * (-a * x * x).exp())
            .collect();
        let table = ReciprocalTable::transform(&ctx, l, &r, &f, &TableOptions::default()).unwrap();
        // int r^(l+2) exp(-a r^2) j_l(q r) dr = sqrt(pi) q^l / (2^(l+2) a^(l+3/2)) exp(-q^2 / 4a)
        let exact = |q: f64| {
            4. * PI * PI.sqrt() * q.powi(l as i32)
                / (2f64.powi(l as i32 + 2) * a.powf(l as f64 + 1.5))
                * (-q * q / (4. * a)).exp()
        };
        let peak = table.values().iter().fold(0f64, |m, v| m.max(v.abs()));
        let at_nodes = table
            .knots()
            .iter()
            .zip(table.values())
            .fold(0f64, |m, (&q, &v)| m.max((v - exact(q)).abs()));
        // Between the nodes the cubic spline is the only error.
        let between = (1..400)
            .map(|i| i as f64 * 0.0731)
            .fold(0f64, |m, q| m.max((table.at(q).unwrap() - exact(q)).abs()));
        println!("l = {l}: peak {peak:.4}, nodes {at_nodes:.2e}, spline {between:.2e}");
        assert!(at_nodes < 2e-7 * peak, "l = {l}: nodes {at_nodes:e}");
        assert!(between < 2e-6 * peak, "l = {l}: spline {between:e}");
        assert_eq!(table.l(), l);
    }
}

#[test]
fn a_generated_record_obeys_parseval_in_every_table() {
    let ctx = context();
    let species = hydrogen();
    let sigma = ION_WIDTH_PER_SPACING * 0.2 * ANGSTROM_TO_BOHR;
    let tables = SpeciesTables::new(&ctx, species, sigma, &TableOptions::default()).unwrap();
    assert!(!tables.projectors.is_empty());
    let all = tables
        .projectors
        .iter()
        .map(|p| (format!("projector l={} i={}", p.l, p.index), &p.table))
        .chain(std::iter::once(("v_sr".to_string(), &tables.local)));
    for (name, table) in all {
        // Both sides computed here, independently of the table's own bookkeeping.
        let (q, f) = (table.knots(), table.values());
        let reciprocal: f64 = q
            .windows(2)
            .zip(f.windows(2))
            .map(|(q, f)| {
                0.5 * (q[1] - q[0]) * (f[0] * f[0] * q[0] * q[0] + f[1] * f[1] * q[1] * q[1])
            })
            .sum::<f64>()
            / (8. * PI * PI * PI);
        let relative = (reciprocal / table.norm() - 1.).abs();
        println!(
            "{name}: support {:.3} Bohr, norm {:.6e}, Parseval {relative:.2e}, floor {:.2e}",
            table.support(),
            table.norm(),
            table.floor()
        );
        assert!(relative < 1e-3, "{name}: {relative:e}");
        assert!((relative - table.floor()).abs() < 1e-12, "{name}");
        // At q = 0 the l = 0 transform is the volume integral.
        if table.l() == 0 && name == "v_sr" {
            assert!(table.at(0.).unwrap().is_finite());
        }
    }
    // The local table at q = 0 is 4 pi int v_sr r^2 dr, formed here from the species' own table.
    let knots = species.ionic.knots.as_slice();
    let short = short_range_potential(
        species.ionic.values.as_slice(),
        species.charge,
        sigma,
        knots,
    )
    .unwrap();
    let volume: f64 = knots
        .windows(2)
        .zip(short.windows(2))
        .map(|(r, v)| 0.5 * (r[1] - r[0]) * (v[0] * r[0] * r[0] + v[1] * r[1] * r[1]))
        .sum::<f64>()
        * 4.
        * PI;
    let table = tables.local.at(0.).unwrap();
    println!("v_sr(0): table {table:.8e}, direct {volume:.8e}");
    assert!((table - volume).abs() < 1e-7 * volume.abs().max(1e-3));
}

#[test]
fn the_short_range_part_of_a_point_ion_has_the_closed_form_and_the_gaussian_ion_has_none() {
    let ctx = context();
    let (charge, sigma) = (1.7, 0.5);
    let r: Vec<f64> = mesh(20_001, 12.).into_iter().map(|x| x.max(1e-6)).collect();
    // v_local = -Z / r: v_sr(q) = -4 pi Z (1 - exp(-sigma^2 q^2 / 2)) / q^2.
    let point: Vec<f64> = r.iter().map(|x| -charge / x).collect();
    let short = short_range_potential(&point, charge, sigma, &r).unwrap();
    let table = ReciprocalTable::transform(&ctx, 0, &r, &short, &TableOptions::default()).unwrap();
    for q in [0.3, 1., 2.5, 7., 15.] {
        let exact = -4. * PI * charge * (1. - (-sigma * sigma * q * q / 2.).exp()) / (q * q);
        let value = table.at(q).unwrap();
        assert!(
            (value - exact).abs() < 1e-5 * exact.abs().max(1e-3),
            "q = {q}: {value} against {exact}"
        );
    }
    // A table that is the Gaussian ion's own potential leaves nothing short range.
    let gaussian = long_range_potential(charge, sigma, &r);
    let none = short_range_potential(&gaussian, charge, sigma, &r).unwrap();
    let zero = ReciprocalTable::transform(&ctx, 0, &r, &none, &TableOptions::default()).unwrap();
    assert!(zero.values().iter().all(|v| *v == 0.));
    assert_eq!(zero.weight_above(1.).unwrap(), 0.);
    assert_eq!(zero.floor(), 0.);
}

#[test]
fn the_weight_above_a_wave_vector_never_increases_and_the_cutoffs_are_ordered() {
    let ctx = context();
    let species = hydrogen();
    let tables = SpeciesTables::new(&ctx, species, 0.5, &TableOptions::default()).unwrap();
    for table in tables
        .projectors
        .iter()
        .map(|p| &p.table)
        .chain(std::iter::once(&tables.local))
    {
        let mut last = f64::INFINITY;
        for i in 0..=800 {
            let q = table.top() * i as f64 / 800.;
            let w = table.weight_above(q).unwrap();
            assert!((0. ..=1.01).contains(&w), "weight {w} at {q}");
            assert!(w <= last * (1. + 1e-12) + 1e-300, "weight rose at {q}");
            last = w;
        }
        assert_eq!(table.weight_above(table.top()).unwrap(), 0.);
        assert!(table.weight_above(0.).unwrap() > 0.99);
        // The amplitude above a wave vector is a running maximum from the top: also monotone.
        let mut previous = f64::INFINITY;
        for i in 0..=100 {
            let a = table
                .amplitude_above(table.top() * i as f64 / 100.)
                .unwrap();
            assert!(a <= previous && a >= 0.);
            previous = a;
        }
        let cutoffs: Vec<Option<f64>> = TOLERANCES
            .iter()
            .map(|&t| table.cutoff(t).unwrap().wavevector())
            .collect();
        for pair in cutoffs.windows(2) {
            if let (Some(a), Some(b)) = (pair[0], pair[1]) {
                assert!(
                    a <= b,
                    "a smaller tolerance needs a larger cutoff: {cutoffs:?}"
                );
            }
        }
        // A tolerance below the Parseval defect is not a number.
        if table.floor() > 0. {
            assert!(matches!(
                table.cutoff(0.5 * table.floor()).unwrap(),
                Cutoff::Unresolved { .. }
            ));
        }
        assert!(table.cutoff(0.).is_err() && table.cutoff(f64::NAN).is_err());
    }
}

#[test]
fn a_wave_vector_beyond_the_table_or_below_zero_raises() {
    let ctx = context();
    let r = mesh(2001, 10.);
    let f: Vec<f64> = r.iter().map(|x| (-x * x).exp()).collect();
    let table = ReciprocalTable::transform(&ctx, 0, &r, &f, &TableOptions::default()).unwrap();
    let top = table.top();
    assert!(table.at(top).is_ok() && table.at(0.).is_ok());
    assert!(table.at(top + 0.5).is_err());
    assert!(table.at(-0.1).is_err());
    assert!(table.at(f64::NAN).is_err());
    assert!(table.weight_above(top + 0.5).is_err());
    assert!(table.amplitude_above(top + 0.5).is_err());
    assert!(table.evaluate((top + 0.5) as f32).is_err());
    assert!(table.value_slope(top + 0.5).is_err());
    // A request the mesh cannot honor is refused by name.
    let options = TableOptions {
        top: 40.,
        oscillation: 1.,
    };
    assert!(ReciprocalTable::transform(&ctx, 0, &r, &f, &options).is_err());
    assert!(ReciprocalTable::transform(&ctx, 7, &r, &f, &TableOptions::default()).is_err());
}

#[test]
fn both_precisions_read_the_same_table() {
    let ctx = context();
    let species = hydrogen();
    let tables = SpeciesTables::new(&ctx, species, 0.5, &TableOptions::default()).unwrap();
    let table = &tables.projectors[0].table;
    let peak = table.values().iter().fold(0f64, |m, v| m.max(v.abs()));
    let (mut worst32, mut worst64) = (0f64, 0f64);
    for i in 0..300 {
        let q = 0.1337 * i as f64;
        let exact = table.at(q).unwrap();
        worst64 = worst64.max((table.evaluate::<f64>(q).unwrap() - exact).abs());
        worst32 = worst32.max((table.evaluate::<f32>(q as f32).unwrap() as f64 - exact).abs());
    }
    println!("float64 {worst64:.1e}, float32 {worst32:.2e} (peak {peak:.3})");
    assert_eq!(worst64, 0.);
    assert!(worst32 < 1e-6 * peak, "{worst32:e}");
}

#[test]
fn the_report_gives_a_cutoff_per_projector_and_the_local_weight_above_each_grid() {
    let ctx = context();
    let species = hydrogen();
    let spacings: Vec<f64> = [0.20, 0.15, 0.12]
        .iter()
        .map(|h| h * ANGSTROM_TO_BOHR)
        .collect();
    let report = species_report(
        &ctx,
        species,
        &spacings,
        &TOLERANCES,
        &TableOptions::default(),
    )
    .unwrap();
    let count: usize = species.channels.iter().map(|c| c.projectors.len()).sum();
    assert_eq!(report.projectors.len(), count);
    assert!(report.spin_orbit.is_empty());
    assert_eq!(report.local.len(), 3);
    for entry in &report.projectors {
        assert_eq!(entry.cutoffs.len(), TOLERANCES.len());
        println!(
            "projector l={} i={}: support {:.2}, floor {:.1e}, cutoffs {:?}",
            entry.l, entry.index, entry.support, entry.floor, entry.cutoffs
        );
    }
    for local in &report.local {
        println!(
            "v_sr spacing {:.3}: sigma {:.3}, Nyquist {:.2}, weight above {:.2e}, amplitude above {:.2e}",
            local.spacing,
            local.sigma,
            local.nyquist,
            local.weight_above_nyquist,
            local.amplitude_above_nyquist
        );
        assert!((local.sigma - ION_WIDTH_PER_SPACING * local.spacing).abs() < 1e-15);
        assert!((0. ..=1.).contains(&local.weight_above_nyquist));
        assert!((0. ..=1.).contains(&local.amplitude_above_nyquist));
    }
    // The envelope is the largest cutoff, and it needs no more as the tolerance grows.
    let loose = report.envelope(0, 0).unwrap();
    let tight = report.envelope(2, 0).unwrap();
    if let (Cutoff::Resolved(a), Cutoff::Resolved(b)) = (loose, tight) {
        assert!(a <= b);
    }
    assert!(report.envelope(0, 3).is_none() && report.envelope(5, 0).is_none());
    assert!(species_report(&ctx, species, &[], &TOLERANCES, &TableOptions::default()).is_err());
}
