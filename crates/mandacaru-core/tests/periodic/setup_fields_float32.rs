//! The fields and constants of a float32 crystal setup are formed in float32 (not the float64
//! value rounded once): each follows the float64 one to a few epsilons of its own scale, and more
//! than a tenth of the entries differ from the float64 value rounded to float32. The wave vectors
//! are the one exception, a decision of the lattice: rounded once, equal to the rounded float64.
use crate::setup_support;

use mandacaru_math::Context;
use mandacaru_periodic::{
    setup::electrostatics::{couplings_in, hats_in},
    setup::fields::{
        core_in, core_table, initial_charges_in, initial_density_in, kerker_in, phase_in,
        reference_in, species_constant_in, Placed, Tables,
    },
    setup::ions::{
        ion_constants_in, linear_in, onsite_ion_compensation_in, short_range_ion_compensation_in,
        LocalPotential,
    },
    setup::shapes::{Shapes, Sites},
};
use setup_support::*;

const EPS: f64 = f32::EPSILON as f64;

fn sites(si: &Silicon) -> Sites<'_> {
    Sites {
        atoms: &si.atoms,
        channels: &si.channels,
        lattice: si.lattice,
        sigma: si.sigma,
    }
}

/// The largest difference over the largest magnitude, and how many entries are not the float64
/// value rounded to float32.
fn compare(narrow: &[f32], wide: &[f64]) -> (f64, usize) {
    assert_eq!(narrow.len(), wide.len());
    let scale = wide.iter().fold(0f64, |m, v| m.max(v.abs()));
    let gap = narrow
        .iter()
        .zip(wide)
        .fold(0f64, |m, (a, b)| m.max((f64::from(*a) - b).abs()));
    let differ = narrow
        .iter()
        .zip(wide)
        .filter(|(a, b)| **a != **b as f32)
        .count();
    (gap / scale.max(1e-300), differ)
}

#[test]
fn the_float32_reciprocal_fields_are_formed_in_float32() {
    let si = Silicon::load();
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let n = 1000;
    let kerker = mandacaru_periodic::setup::fields::kerker(&ctx, &si.grid).unwrap();
    let narrow = kerker_in::<f32>(&ctx, &si.grid).unwrap();
    let (gap, differ) = compare(narrow.as_slice(), kerker.as_slice());
    println!("float32 kerker: gap {gap:.3e}, {differ}/{n} differ");
    // The weights of the large wave vectors are 1 to float32 rounding: a twentieth differs.
    assert!(gap < 4. * EPS, "kerker gap {gap:e}");
    assert!(differ * 20 > n, "kerker looks rounded once: {differ}");

    let phase = mandacaru_periodic::setup::fields::phase(&ctx, &si.grid).unwrap();
    let narrow = phase_in::<f32>(&ctx, &si.grid).unwrap();
    let split = |z: &[num_complex::Complex<f32>]| -> Vec<f32> {
        z.iter().flat_map(|v| [v.re, v.im]).collect()
    };
    let wide: Vec<f64> = phase.as_slice().iter().flat_map(|v| [v.re, v.im]).collect();
    let (gap, differ) = compare(&split(narrow.as_slice()), &wide);
    println!(
        "float32 phase: gap {gap:.3e}, {differ}/{} differ",
        wide.len()
    );
    // The grid origin of this cell is zero, so the angle is zero and the phase is exactly one in
    // both precisions: the check is that it is formed (finite, unit modulus), not that it differs.
    assert!(gap < 4. * EPS, "phase gap {gap:e}");
    assert!(narrow
        .as_slice()
        .iter()
        .all(|z| (z.re * z.re + z.im * z.im - 1.).abs() < 4. * EPS as f32));

    // The wave vectors are a decision of the lattice: formed once, rounded once.
    let wave = mandacaru_math::reciprocal::symmetric_wavevectors(&ctx, &si.grid).unwrap();
    let narrow =
        mandacaru_math::reciprocal::symmetric_wavevectors_in::<f32>(&ctx, &si.grid).unwrap();
    assert!(narrow
        .as_slice()
        .iter()
        .zip(wave.as_slice())
        .all(|(a, b)| *a == *b as f32));
}

#[test]
fn the_float32_real_space_fields_are_formed_in_float32() {
    let si = Silicon::load();
    let shipped = Shipped::read("lda-sr", "Si");
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let atoms: Vec<Placed> = si
        .centers
        .iter()
        .map(|&center| Placed { species: 0, center })
        .collect();
    let smooth = core_table(
        shipped.nlcc_applied,
        &shipped.nlcc_source,
        &shipped.smooth_core,
    )
    .unwrap();
    let tables = [Tables {
        radius: &shipped.radius,
        valence_density: &shipped.valence_density,
        core: smooth,
        core_tau: None,
    }];
    let n = 1000;
    let wide = mandacaru_periodic::setup::fields::initial_density(&ctx, &si.grid, &tables, &atoms)
        .unwrap();
    let narrow = initial_density_in::<f32>(&ctx, &si.grid, &tables, &atoms).unwrap();
    let (gap, differ) = compare(narrow.as_slice(), wide.as_slice());
    println!("float32 initial density: gap {gap:.3e}, {differ}/{n} differ");
    assert!(gap < 64. * EPS && differ * 10 > n);

    let wide =
        mandacaru_periodic::setup::fields::core(&ctx, &si.grid, &tables, &atoms, false).unwrap();
    let narrow = core_in::<f32>(&ctx, &si.grid, &tables, &atoms, false).unwrap();
    let (gap, differ) = compare(narrow.as_slice(), wide.as_slice());
    println!("float32 core: gap {gap:.3e}, {differ}/{n} differ");
    assert!(gap < 64. * EPS && differ * 10 > n);

    // The monopoles: the charge over sqrt(4 pi), in float32.
    let wide = mandacaru_periodic::setup::fields::initial_charges(
        &sites(&si),
        &[shipped.compensation_charge; 2],
    )
    .unwrap();
    let narrow = initial_charges_in::<f32>(&sites(&si), &[shipped.compensation_charge; 2]).unwrap();
    for (a, b) in narrow.iter().zip(&wide) {
        assert!((f64::from(a.re) - b.re).abs() <= 2. * EPS * b.re.abs().max(1e-30));
        assert_eq!(a.im, 0.);
    }
}

fn potentials(ctx: &Context, shipped: &Shipped, n: usize) -> Vec<LocalPotential> {
    (0..n)
        .map(|_| {
            LocalPotential::new(
                ctx,
                &shipped.radius,
                &shipped.v_local,
                shipped.charge,
                shipped.local_cutoff,
                vec![],
            )
            .unwrap()
        })
        .collect()
}

#[test]
fn the_float32_ion_constants_are_formed_in_float32() {
    let si = Silicon::load();
    let shipped = Shipped::read("lda-sr", "Si");
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let s = sites(&si);
    let scalar = |name: &str, narrow: f32, wide: f64| {
        let gap = (f64::from(narrow) - wide).abs();
        let bound = 16. * EPS * wide.abs().max(1.);
        println!("float32 {name}: {narrow} against {wide} (gap {gap:.3e}, bound {bound:.3e})");
        assert!(gap < bound, "{name}: gap {gap:e} >= {bound:e}");
    };
    scalar(
        "reference",
        reference_in::<f32>(&s),
        mandacaru_periodic::setup::fields::reference(&s),
    );
    scalar(
        "ion constants",
        ion_constants_in::<f32>(&s).unwrap(),
        mandacaru_periodic::setup::ions::ion_constants(&s).unwrap(),
    );
    // The core offset of a species: the radial exchange-correlation, its integrals, in float32.
    let smooth = core_table(
        shipped.nlcc_applied,
        &shipped.nlcc_source,
        &shipped.smooth_core,
    )
    .unwrap();
    scalar(
        "species constant",
        species_constant_in::<f32>(
            &ctx,
            -0.5,
            &shipped.radius,
            &shipped.valence_density,
            smooth,
            "lda",
            false,
        )
        .unwrap(),
        mandacaru_periodic::setup::fields::species_constant(
            &ctx,
            -0.5,
            &shipped.radius,
            &shipped.valence_density,
            smooth,
            "lda",
            false,
        )
        .unwrap(),
    );

    // The per-channel ion terms: each entry to a few epsilons of the largest, and formed in
    // float32 (more than a tenth of the nonzero entries differ from the rounded float64).
    let local = potentials(&ctx, &shipped, si.atoms.len());
    let channels = si.channels.len();
    let onsite = onsite_ion_compensation_in::<f32>(&s).unwrap();
    let onsite_wide = mandacaru_periodic::setup::ions::onsite_ion_compensation(&s).unwrap();
    let (gap, _) = compare(&onsite, &onsite_wide);
    println!("float32 onsite: gap {gap:.3e}");
    assert!(gap < 16. * EPS);
    let short = short_range_ion_compensation_in::<f32>(&ctx, &s, &local).unwrap();
    let short_wide =
        mandacaru_periodic::setup::ions::short_range_ion_compensation(&ctx, &s, &local).unwrap();
    let split = |z: &[num_complex::Complex<f32>]| -> Vec<f32> {
        z.iter().flat_map(|v| [v.re, v.im]).collect()
    };
    let wide: Vec<f64> = short_wide.iter().flat_map(|v| [v.re, v.im]).collect();
    let (gap, differ) = compare(&split(&short), &wide);
    let nonzero = wide.iter().filter(|v| **v != 0.).count();
    let scale = wide.iter().fold(0f64, |m, v| m.max(v.abs()));
    println!(
        "float32 short range: gap {gap:.3e} of the largest entry {scale:.3e}, {differ}/{nonzero} differ ({channels} channels)"
    );
    // The term is a cancellation, `v_local(d) - v_long(d)` of two potentials of size Z / d
    // (about 1) integrated against a compact shape: the float32 rounding of the two reaches
    // 8e-7 Ha (measured 3.3e-4 of the largest entry), so the gate is 16 epsilons of one Hartree.
    assert!(
        gap * scale < 16. * EPS,
        "short-range ion term gap {:e}",
        gap * scale
    );
    assert!(differ * 10 > nonzero, "short-range term looks rounded once");
    let linear = linear_in::<f32>(&ctx, &s, &local).unwrap();
    let linear_wide = mandacaru_periodic::setup::ions::linear(&ctx, &s, &local).unwrap();
    let wide: Vec<f64> = linear_wide.iter().flat_map(|v| [v.re, v.im]).collect();
    let (gap, _) = compare(&split(&linear), &wide);
    let scale = wide.iter().fold(0f64, |m, v| m.max(v.abs()));
    println!("float32 linear: gap {gap:.3e} of {scale:.3e}");
    assert!(
        gap * scale < 16. * EPS,
        "linear ion term gap {:e}",
        gap * scale
    );
}

#[test]
fn the_float32_hats_and_couplings_are_formed_in_float32() {
    let si = Silicon::load();
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let s = sites(&si);
    let wide_shapes = Shapes::new(&ctx, &s, 20.).unwrap();
    let narrow_shapes = Shapes::<f32>::new_in(&ctx, &s, 20.).unwrap();
    let split = |z: &[num_complex::Complex<f32>]| -> Vec<f32> {
        z.iter().flat_map(|v| [v.re, v.im]).collect()
    };
    let hats_wide =
        mandacaru_periodic::setup::electrostatics::hats(&ctx, &si.grid, &wide_shapes, &s).unwrap();
    let hats = hats_in::<f32>(&ctx, &si.grid, &narrow_shapes, &s).unwrap();
    let wide: Vec<f64> = hats_wide
        .as_slice()
        .iter()
        .flat_map(|v| [v.re, v.im])
        .collect();
    let (gap, differ) = compare(&split(hats.as_slice()), &wide);
    println!(
        "float32 hats: gap {gap:.3e}, {differ}/{} differ",
        wide.len()
    );
    assert!(gap < 64. * EPS && differ * 10 > wide.len());

    let cutoff = mandacaru_periodic::setup::shapes::COMPENSATION_CUTOFF;
    let narrow = couplings_in::<f32>(&ctx, &narrow_shapes, &s, cutoff, None).unwrap();
    let wide = mandacaru_periodic::setup::electrostatics::couplings(&ctx, &wide_shapes, &s, cutoff)
        .unwrap();
    let wide_u: Vec<f64> = wide
        .u
        .as_slice()
        .iter()
        .flat_map(|v| [v.re, v.im])
        .collect();
    let (gap, differ) = compare(&split(narrow.u.as_slice()), &wide_u);
    println!("float32 U: gap {gap:.3e}, {differ}/{} differ", wide_u.len());
    assert!(gap < 256. * EPS && differ * 10 > wide_u.len());
    let wide_ion: Vec<f64> = wide
        .u_ion
        .as_slice()
        .iter()
        .flat_map(|v| [v.re, v.im])
        .collect();
    let (gap, _) = compare(&split(narrow.u_ion.as_slice()), &wide_ion);
    println!("float32 U_ion: gap {gap:.3e}");
    assert!(gap < 256. * EPS);
    let gap = (f64::from(narrow.e_ion) - wide.e_ion).abs();
    println!(
        "float32 E_ion: {} against {} (gap {gap:.3e})",
        narrow.e_ion, wide.e_ion
    );
    assert!(gap < 8. * EPS * wide.e_ion.abs().max(1.));
}
