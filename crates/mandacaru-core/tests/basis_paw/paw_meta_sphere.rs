//! The sphere terms an r2SCAN calculation takes from a PBE record (`mandacaru_paw::meta_sphere`):
//! what changes, that the change is the derivative of the sphere energy, that it is made once, and
//! that every functional that is not a meta-GGA leaves the record as it is. Needs
//! `MANDACARU_PAW_PATH`.
use crate::paw_record_support::library;

use mandacaru_math::{Context, Result};
use mandacaru_models::spherical::{exchange_correlation, exchange_correlation_meta};
use mandacaru_paw::{
    data::Species,
    generate::tau::{kinetic_density, Orbital},
    meta_sphere::{spheres_for, SphereShift},
    record::PawDataset,
};
use std::{f64::consts::PI, sync::Arc};

fn record(ctx: &Context, element: &str) -> PawDataset {
    let path = library().join("pbe-sr").join(format!("{element}.parquet"));
    PawDataset::read(ctx, &path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The spherically averaged, spin-summed kinetic-energy density of the all-electron core of
/// `record`: its stored orbitals (`u = r R`) as radial waves.
fn core_tau(record: &PawDataset) -> Vec<f64> {
    let r = record.r.as_slice();
    let states = record
        .core_states
        .as_ref()
        .expect("a record carries its core states");
    let radial: Vec<Vec<f64>> = states
        .iter()
        .map(|s| {
            s.orbital
                .as_slice()
                .iter()
                .zip(r)
                .map(|(u, r)| u / r)
                .collect()
        })
        .collect();
    let orbitals: Vec<Orbital<'_>> = states
        .iter()
        .zip(&radial)
        .map(|(s, radial)| Orbital {
            l: s.l as usize,
            electrons: s.occupation,
            radial,
        })
        .collect();
    kinetic_density(r, &orbitals).unwrap()
}

/// The sphere energy `E_xc[AE] - E_xc[PS]` of the reference atom with the occupation of reference
/// `which = (l, index)` changed by `delta` electrons, for the record's own functional and for
/// r2SCAN at the pair (density, kinetic-energy density) the partial waves make; the difference of
/// the two.
fn sphere_energy_change(
    ctx: &Context,
    record: &PawDataset,
    species: &Species,
    which: (usize, usize),
    delta: f64,
) -> Result<f64> {
    let r = record.r.as_slice();
    let n = r.len();
    let relativistic = record.relativistic_exchange;
    let mut rho_ae = record.core_density.as_slice().to_vec();
    let mut rho_ps: Vec<f64> = if record.nlcc.applied {
        record
            .valence_density
            .as_slice()
            .iter()
            .zip(record.smooth_core_density.as_slice())
            .map(|(a, b)| a + b)
            .collect()
    } else {
        record.valence_density.as_slice().to_vec()
    };
    let mut tau_ae = core_tau(record);
    let mut tau_ps = if record.nlcc.applied {
        match &record.smooth_core_tau {
            Some(stored) => stored.as_slice().to_vec(),
            None => {
                let core = mandacaru_math::spline::Cubic::new(
                    ctx,
                    ctx.copy_slice(r)?,
                    ctx.copy_slice(record.smooth_core_density.as_slice())?,
                )?;
                mandacaru_paw::fields::core_kinetic(ctx, &core)?
                    .values
                    .as_slice()
                    .to_vec()
            }
        }
    } else {
        vec![0.; n]
    };
    let mut ae_valence = vec![0.; n];
    for channel in &species.channels {
        let occupations = record.channels[&(channel.l as u32)].occupations.data();
        for (i, (ae, ps)) in channel.ae.iter().zip(&channel.ps).enumerate() {
            let occupation = occupations[i] + if (channel.l, i) == which { delta } else { 0. };
            for k in 0..n {
                rho_ae[k] += occupation * ae[k] * ae[k] / (4. * PI);
                ae_valence[k] += occupation * ae[k] * ae[k] / (4. * PI);
            }
            // The smooth side keeps the stored valence density, with the change added.
            if (channel.l, i) == which {
                for k in 0..n {
                    rho_ps[k] += delta * ps[k] * ps[k] / (4. * PI);
                }
            }
            let orbital = |radial: &[f64]| {
                kinetic_density(
                    r,
                    &[Orbital {
                        l: channel.l,
                        electrons: occupation,
                        radial,
                    }],
                )
            };
            for (t, v) in tau_ae.iter_mut().zip(orbital(ae)?) {
                *t += v;
            }
            let unchanged = if (channel.l, i) == which { delta } else { 0. };
            let shifted = kinetic_density(
                r,
                &[Orbital {
                    l: channel.l,
                    electrons: occupations[i] + unchanged,
                    radial: ps,
                }],
            )?;
            for (t, v) in tau_ps.iter_mut().zip(shifted) {
                *t += v;
            }
        }
    }
    // The smooth valence tau of the stored density is formed from the waves, as the shift does.
    let own = |rho: &[f64]| exchange_correlation(ctx, r, rho, &record.xc, relativistic);
    let meta = |rho: &[f64], tau: &[f64]| {
        exchange_correlation_meta(ctx, r, rho, tau, "r2scan", relativistic)
    };
    let old = own(&rho_ae)?.energy - own(&rho_ps)?.energy;
    let new = meta(&rho_ae, &tau_ae)?.xc.energy - meta(&rho_ps, &tau_ps)?.xc.energy;
    Ok(new - old)
}

/// The change of the linearized sphere block of each reference is the derivative of the sphere
/// energy in that reference's occupation: the energy of the all-electron and smooth densities
/// with their kinetic-energy densities, r2SCAN against the record's PBE, differenced in the
/// occupation (the diagonal of the shift's block, per electron).
#[test]
fn the_shift_of_a_block_is_the_derivative_of_the_sphere_energy_in_the_occupation() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        for element in ["H", "O"] {
            let ds = record(&ctx, element);
            let species = Species::from_dataset(&ctx, &ds, false, false).unwrap();
            let shift = SphereShift::new(&ctx, &ds, "r2scan").unwrap();
            let step = 1e-3;
            for channel in &species.channels {
                let occupations = ds.channels[&(channel.l as u32)].occupations.data();
                for (i, &occupation) in occupations.iter().enumerate() {
                    if occupation <= 0. {
                        continue;
                    }
                    let up =
                        sphere_energy_change(&ctx, &ds, &species, (channel.l, i), step).unwrap();
                    let down =
                        sphere_energy_change(&ctx, &ds, &species, (channel.l, i), -step).unwrap();
                    let slope = (up - down) / (2. * step);
                    let block = shift.blocks[&(channel.l as u32)][(i, i)];
                    println!(
                        "{element} l={} reference {i}: block {block:.8}, dE/dn {slope:.8}",
                        channel.l
                    );
                    assert!(block.is_finite() && slope.is_finite());
                    assert!(
                        (block - slope).abs() < 2e-5 * (1. + slope.abs()),
                        "{element} l={} reference {i}: block {block}, derivative {slope}",
                        channel.l
                    );
                }
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// At the reference occupations the linearized change is the change of the sphere energy itself:
/// the constant plus the occupation-weighted blocks equals the r2SCAN-against-PBE difference of
/// `E_xc[AE] - E_xc[PS]` of the reference atom. Hydrogen has no core, so the identity is exact
/// there (to the quadrature of the blocks' range). A record with a core carries the
/// core-valence cross term of its valence-only constant (`OneCenterEnergies::
/// core_valence_xc_omitted`), which the PBE record omits by construction and so does the shift;
/// oxygen's is printed, not asserted.
#[test]
fn at_the_reference_the_linearized_change_is_the_change_of_the_sphere_energy() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    for element in ["H", "O"] {
        let ds = record(&ctx, element);
        let species = Species::from_dataset(&ctx, &ds, false, false).unwrap();
        let shift = SphereShift::new(&ctx, &ds, "r2scan").unwrap();
        let direct = sphere_energy_change(&ctx, &ds, &species, (0, 0), 0.).unwrap();
        let mut linear = shift.constant;
        for channel in &species.channels {
            let occupations = ds.channels[&(channel.l as u32)].occupations.data();
            for (i, &occupation) in occupations.iter().enumerate() {
                linear += occupation * shift.blocks[&(channel.l as u32)][(i, i)];
            }
        }
        println!("{element}: direct {direct:.8} Ha, constant + blocks {linear:.8} Ha");
        if element == "H" {
            assert!(
                (direct - linear).abs() < 2e-7,
                "{element}: direct {direct}, linearized {linear}"
            );
        }
    }
}

/// An r2SCAN run on a PBE record has r2SCAN spheres: its one-center constant and its coupling
/// differ from the record's, the change of each block is symmetric, and the species of a PBE (or
/// LDA, or HSE06) run is the record's own, bit for bit.
#[test]
fn the_spheres_of_an_r2scan_run_are_r2scan_and_those_of_every_other_functional_are_not() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let ds = record(&ctx, "O");
        let own = Species::from_dataset(&ctx, &ds, true, false).unwrap();
        for functional in ["lda", "pbe", "hse06", "pbe+rvv10", "hf"] {
            let same = Species::from_dataset_for(&ctx, &ds, true, false, Some(functional)).unwrap();
            assert_eq!(
                same.dft_constant.to_bits(),
                own.dft_constant.to_bits(),
                "{functional}"
            );
            for (a, b) in same.channels.iter().zip(&own.channels) {
                let bits =
                    |m: &nalgebra::DMatrix<f64>| m.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a.coupling), bits(&b.coupling), "{functional}");
                assert_eq!(bits(&a.xc), bits(&b.xc), "{functional}");
            }
        }
        let meta = Species::from_dataset_for(&ctx, &ds, true, false, Some("r2scan")).unwrap();
        let with_rvv10 =
            Species::from_dataset_for(&ctx, &ds, true, false, Some("r2scan+rvv10")).unwrap();
        println!(
            "O constant: PBE {:.9} Ha, r2SCAN {:.9} Ha (shift {:.6e})",
            own.dft_constant,
            meta.dft_constant,
            meta.dft_constant - own.dft_constant
        );
        assert!((meta.dft_constant - own.dft_constant).abs() > 1e-6);
        assert_eq!(
            meta.dft_constant.to_bits(),
            with_rvv10.dft_constant.to_bits()
        );
        for (a, b) in meta.channels.iter().zip(&own.channels) {
            // The record's own xc block, the part the Hartree-Fock removal subtracts, is kept.
            assert_eq!(a.xc, b.xc);
            let change = &a.coupling - &b.coupling;
            assert!(change.iter().any(|v| v.abs() > 1e-8), "l = {}", a.l);
            let skew = (&change - change.transpose())
                .iter()
                .fold(0f64, |m, v| m.max(v.abs()));
            assert!(
                skew < 1e-9 * (1. + change.amax()),
                "l = {}: skew {skew:e}",
                a.l
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The record a crystal reads is made once: `spheres_for` shares the record of every functional
/// that is not a meta-GGA, builds a new one for r2SCAN that carries the shift (the coupling, the
/// constant and its mark), and leaves that one alone the second time (a rebuilt setup does not
/// shift twice). A shift of nothing is an exact copy.
#[test]
fn a_crystal_reads_the_shifted_record_once_and_a_zero_shift_is_an_exact_copy() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let original = Arc::new(record(&ctx, "Si"));
        for functional in ["lda", "pbe", "hse06"] {
            let read = spheres_for(&ctx, vec![original.clone()], functional).unwrap();
            assert!(Arc::ptr_eq(&read[0], &original), "{functional}");
        }
        let first = spheres_for(&ctx, vec![original.clone()], "r2scan").unwrap();
        assert!(!Arc::ptr_eq(&first[0], &original));
        assert_eq!(first[0].sphere_functional, Some("r2scan"));
        assert_ne!(
            first[0].one_center_energy.to_bits(),
            original.one_center_energy.to_bits()
        );
        let again = spheres_for(&ctx, first.clone(), "r2scan").unwrap();
        assert!(Arc::ptr_eq(&again[0], &first[0]));
        // Everything but the sphere terms is carried exactly.
        assert_eq!(first[0].r.as_slice(), original.r.as_slice());
        assert_eq!(
            first[0].valence_density.as_slice(),
            original.valence_density.as_slice()
        );
        let (a, b) = (&first[0].channels[&0], &original.channels[&0]);
        assert_eq!(a.projectors[0].as_slice(), b.projectors[0].as_slice());
        assert_ne!(a.coupling.data(), b.coupling.data());

        let nothing = SphereShift {
            blocks: original
                .channels
                .iter()
                .map(|(l, c)| {
                    let side = c.occupations.data().len();
                    (*l, nalgebra::DMatrix::zeros(side, side))
                })
                .collect(),
            constant: 0.,
        };
        let copy = original
            .with_sphere_shift(&ctx, &nothing, "r2scan")
            .unwrap();
        assert_eq!(
            copy.content_sha256(&ctx).unwrap(),
            original.content_sha256(&ctx).unwrap()
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
