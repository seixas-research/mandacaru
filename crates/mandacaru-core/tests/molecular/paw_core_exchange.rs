//! The core-valence exchange of PAW Hartree-Fock (`paw::core_exchange`):
//!
//! - C2: the angular factor `(q_c / 2) (l L l_c; 0 0 0)^2` of the closed form equals an
//!   independent product quadrature over the sphere (Gauss-Legendre in `cos theta`, uniform in
//!   `phi`) of the explicit `m_c` sum of real Gaunt integrals, for `l, l_c <= 3`, at every `m`;
//!   and the term reduces, for a closed `s` core, to the one-multipole form the 1s-only path used.
//! - C0: for every Li-Ne dataset of `lda-sr/` and `pbe-sr/` (a single closed 1s core), the term
//!   built from the core orbital solved again on the dataset's own atom equals the term built
//!   from the orbital the stored density gives (`sqrt(2 pi n_c)`), to twice the density's
//!   reproduction error.
//!
//! - the wiring: `FrozenCore` builds the core of a record's stored states or refuses it by
//!   name; the molecule's and the supercell's one-center operator (`hartree_fock_onsite_channels`,
//!   one owner) is the closed-1s term for Li-Ne and the multi-shell term for Si and Cu, in the raw
//!   projector basis (`V^-1 X V^-T`); a record without core states or with an open subshell is
//!   refused naming its element; the molecular Hartree-Fock of SiH4 and Cu2 converges.
//!
//! Needs `MANDACARU_PAW_PATH` (read only).
use crate::paw_molecular_support;
use crate::paw_supercell_support;

use mandacaru_math::angular::real;
use mandacaru_math::Context;
use mandacaru_molecular::ScfOptions;
use mandacaru_paw::atom_terms::hartree_fock_onsite_channels;
use mandacaru_paw::{
    core_exchange::core_valence_exchange, core_exchange::CoreShell, core_exchange::FrozenCore,
    core_exchange::StoredShell, onecenter_radial::three_j_squared, pair_tables::coulomb,
    record::PawDataset,
};
use nalgebra::DMatrix;
use paw_molecular_support::dataset;
use std::f64::consts::PI;
use std::path::PathBuf;

/// Gauss-Legendre nodes and weights on [-1, 1] (Newton on the Legendre recurrence).
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.; n];
    let mut w = vec![0.; n];
    for i in 0..n {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (mut p0, mut p1) = (1., z);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let dp = n as f64 * (z * p1 - p0) / (z * z - 1.);
            let step = p1 / dp;
            z -= step;
            if step.abs() < 1e-16 {
                let (mut p0, mut p1) = (1., z);
                for k in 2..=n {
                    let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                let dp = n as f64 * (z * p1 - p0) / (z * z - 1.);
                x[i] = z;
                w[i] = 2. / ((1. - z * z) * dp * dp);
                break;
            }
        }
    }
    (x, w)
}

#[test]
fn the_angular_factor_is_the_m_sum_of_gaunt_integrals_by_quadrature() {
    let (nodes, weights) = gauss_legendre(24);
    let phis = 48;
    // Integral over the sphere of Y_a Y_b Y_c (real harmonics), by the product rule.
    let integral = |a: (usize, i32), b: (usize, i32), c: (usize, i32)| -> f64 {
        let mut sum = 0.;
        for (x, w) in nodes.iter().zip(&weights) {
            let theta = x.acos();
            for k in 0..phis {
                let phi = 2. * PI * k as f64 / phis as f64;
                sum += w
                    * (2. * PI / phis as f64)
                    * real(a.0, a.1, theta, phi)
                    * real(b.0, b.1, theta, phi)
                    * real(c.0, c.1, theta, phi);
            }
        }
        sum
    };
    for l in 0..=3usize {
        for lc in 0..=3usize {
            for big_l in l.abs_diff(lc)..=l + lc {
                let closed = (2 * lc + 1) as f64 * three_j_squared(l, big_l, lc).unwrap();
                for m in -(l as i32)..=(l as i32) {
                    // A full core shell, summed over m_c and over the multipole's M.
                    let mut quadrature = 0.;
                    for mc in -(lc as i32)..=(lc as i32) {
                        for big_m in -(big_l as i32)..=(big_l as i32) {
                            let g = integral((l, m), (lc, mc), (big_l, big_m));
                            quadrature += 4. * PI / (2 * big_l + 1) as f64 * g * g;
                        }
                    }
                    assert!(
                        (quadrature - closed).abs() < 1e-12,
                        "l={l} lc={lc} L={big_l} m={m}: quadrature {quadrature} closed {closed}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_closed_s_core_reduces_to_the_single_multipole_term() {
    let n = 400;
    let r: Vec<f64> = (1..=n).map(|i| 0.01 * i as f64).collect();
    let core: Vec<f64> = r.iter().map(|x| 2. * (-2. * x).exp()).collect();
    let waves: Vec<Vec<f64>> = (0..2)
        .map(|k| {
            r.iter()
                .map(|x| x.powi(2) * (-(1. + k as f64) * x).exp())
                .collect()
        })
        .collect();
    for l in 0..=3usize {
        let got = core_valence_exchange(
            &r,
            l,
            &waves,
            &[CoreShell {
                l: 0,
                occupation: 2.,
                radial: &core,
            }],
            n,
        )
        .unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let left: Vec<f64> = (0..n).map(|k| waves[i][k] * core[k]).collect();
                let right: Vec<f64> = (0..n).map(|k| waves[j][k] * core[k]).collect();
                let want = -0.5 * (coulomb(&r, &left, &right, l) + coulomb(&r, &right, &left, l))
                    / (2 * l + 1) as f64;
                assert!(
                    (got[(i, j)] - want).abs() <= 1e-14 * want.abs().max(1e-300),
                    "l={l} ({i}, {j}): {} {want}",
                    got[(i, j)]
                );
            }
        }
    }
}

/// The first `extent` points of `r` that hold the core: where the trapezoid charge of `n_c`
/// reaches `1 - 1e-14` of its total, plus two (the 1s-only path's rule).
fn extent(r: &[f64], core: &[f64]) -> usize {
    // The very expressions of `FrozenCore::from_states_in` (the total as a trapezoid of
    // `4 pi r^2 n`, each interval as `4 pi (r^2 n + r^2 n)` times the half step): the
    // `1 - 1e-14` test sits at the rounding of the sum, so another association of the same
    // terms can land one grid point away (O of pbe-sr: 288 against 289).
    let four_pi = 4. * PI;
    let total = r
        .windows(2)
        .zip(core.windows(2))
        .map(|(x, n)| {
            let (a, b) = (four_pi * x[0] * x[0] * n[0], four_pi * x[1] * x[1] * n[1]);
            0.5 * (x[1] - x[0]) * (a + b)
        })
        .fold(-0., |sum, term| sum + term);
    let mut integrated = 0.;
    for i in 1..r.len() {
        integrated += 0.5
            * (r[i] - r[i - 1])
            * 4.
            * PI
            * (r[i - 1] * r[i - 1] * core[i - 1] + r[i] * r[i] * core[i]);
        if integrated >= (1. - 1e-14) * total {
            return (i + 2).min(r.len());
        }
    }
    r.len()
}

/// The stored states of `dataset` as the wiring reads them.
fn stored(dataset: &PawDataset) -> Vec<StoredShell<'_>> {
    dataset
        .core_states
        .as_ref()
        .expect("a version-3 record")
        .iter()
        .map(|s| StoredShell {
            n: s.n,
            l: s.l,
            occupation: s.occupation,
            orbital: s.orbital.as_slice(),
        })
        .collect()
}

/// `V^-1 X V^-T`, the operator of a channel in the raw projector basis from its bare `X`.
fn raw_basis(vanderbilt: &[f64], x: &DMatrix<f64>) -> DMatrix<f64> {
    let n = x.nrows();
    let inverse = DMatrix::from_row_slice(n, n, vanderbilt)
        .try_inverse()
        .unwrap();
    &inverse * x * inverse.transpose()
}

fn largest(m: &DMatrix<f64>) -> f64 {
    m.iter().fold(0f64, |a, v| a.max(v.abs()))
}

/// A hydrogenic-like core of three closed subshells on a grid: `1s`, `2s` and `2p` as smooth
/// radial functions (not eigenstates), with the density they sum.
fn synthetic_core() -> (Vec<f64>, Vec<f64>, Vec<(u32, u32, f64, Vec<f64>)>) {
    let r: Vec<f64> = (1..=600).map(|i| 0.01 * i as f64).collect();
    let u = |l: u32, k: f64| -> Vec<f64> {
        r.iter()
            .map(|x| x.powi(l as i32 + 1) * (-k * x).exp())
            .collect()
    };
    let norm = |u: &mut Vec<f64>| {
        let s: f64 = u
            .windows(2)
            .zip(r.windows(2))
            .map(|(v, x)| 0.5 * (x[1] - x[0]) * (v[0].powi(2) + v[1].powi(2)))
            .sum();
        u.iter_mut().for_each(|v| *v /= s.sqrt());
    };
    let mut states = vec![
        (1, 0, 2., u(0, 6.)),
        (2, 0, 2., u(0, 2.)),
        (2, 1, 6., u(1, 2.5)),
    ];
    states.iter_mut().for_each(|s| norm(&mut s.3));
    let density = (0..r.len())
        .map(|k| {
            states.iter().map(|s| s.2 * s.3[k].powi(2)).sum::<f64>() / (4. * PI * r[k].powi(2))
        })
        .collect();
    (r, density, states)
}

fn shells_of(states: &[(u32, u32, f64, Vec<f64>)]) -> Vec<StoredShell<'_>> {
    states
        .iter()
        .map(|s| StoredShell {
            n: s.0,
            l: s.1,
            occupation: s.2,
            orbital: &s.3,
        })
        .collect()
}

#[test]
fn a_core_the_states_cannot_describe_is_refused_by_name() {
    let (r, density, states) = synthetic_core();
    let electrons = 10.;
    assert!(FrozenCore::from_states("Xx", &r, &density, electrons, &shells_of(&states)).is_ok());
    let reason = |states: &[(u32, u32, f64, Vec<f64>)], electrons: f64, density: &[f64]| {
        FrozenCore::from_states("Xx", &r, density, electrons, &shells_of(states))
            .err()
            .unwrap()
    };
    // No states for nonzero core, an overfull subshell, a different charge, a different density:
    // each names the element and what is wrong.
    assert!(reason(&[], electrons, &density).contains("Xx: the dataset lists no core states"));
    let mut overfull = states.clone();
    overfull[2].2 = 7.;
    let text = reason(&overfull, 11., &density);
    assert!(
        text.contains("Xx") && text.contains("holds 7 of 6"),
        "{text}"
    );
    // An open subshell with matching electrons and density succeeds with spin-averaged fractional
    // occupancy, and is marked non-closed.
    let mut open = states.clone();
    open[2].2 = 4.;
    let open_density: Vec<f64> = (0..r.len())
        .map(|k| {
            open.iter()
                .map(|s| s.2 * s.3[k].powi(2) / (4. * PI * r[k].powi(2)))
                .sum()
        })
        .collect();
    let open_core =
        FrozenCore::from_states("Xx", &r, &open_density, 8., &shells_of(&open)).unwrap();
    assert!(!open_core.is_closed());
    // An absent core (0 electrons, empty density, no states) succeeds with zero exchange.
    let empty_density = vec![0.; r.len()];
    let empty_core = FrozenCore::from_states("Hh", &r, &empty_density, 0., &[]).unwrap();
    assert!(empty_core.is_closed());
    let text = reason(&states, 9., &density);
    assert!(text.contains("Xx") && text.contains("hold"), "{text}");
    let mut bent = density.clone();
    bent[100] *= 1.01;
    let text = reason(&states, electrons, &bent);
    assert!(
        text.contains("Xx") && text.contains("stored core density"),
        "{text}"
    );
    let mut short = states.clone();
    short[0].3.pop();
    assert!(reason(&short, electrons, &density).contains("points on a grid"));
}

#[test]
fn the_exchange_of_a_frozen_core_is_the_sum_of_its_subshells() {
    let (r, density, states) = synthetic_core();
    let core = FrozenCore::from_states("Xx", &r, &density, 10., &shells_of(&states)).unwrap();
    let waves: Vec<Vec<f64>> = (0..2)
        .map(|k| {
            r.iter()
                .map(|x| x.powi(2) * (-(0.8 + k as f64) * x).exp())
                .collect()
        })
        .collect();
    for l in 0..=3usize {
        let total = core.exchange(&r, l, &waves).unwrap();
        let mut sum = DMatrix::zeros(2, 2);
        for s in &states {
            // The subshell alone, on its own density.
            let rho: Vec<f64> = (0..r.len())
                .map(|k| s.2 * s.3[k].powi(2) / (4. * PI * r[k].powi(2)))
                .collect();
            let alone = [StoredShell {
                n: s.0,
                l: s.1,
                occupation: s.2,
                orbital: &s.3,
            }];
            sum += FrozenCore::from_states("Xx", &r, &rho, s.2, &alone)
                .unwrap()
                .exchange(&r, l, &waves)
                .unwrap();
        }
        // Each subshell is cut where its own charge is complete to 1e-14 (its extent), the sum
        // where the whole core's is: the terms differ by the tail beyond the smaller extents, which
        // is first order in the core amplitude there (about the square root of the 1e-14 charge
        // left out, so a few 1e-9 of the term: 5.6e-9 measured for l = 0).
        let gap = largest(&(&total - &sum)) / largest(&total);
        println!("synthetic core, l = {l}: sum of subshells against the whole core {gap:.2e}");
        assert!(gap <= 1e-7, "l = {l}: {gap:e}");
        // The valence's exchange with a core is attractive: negative semidefinite.
        let eigenvalues = total.symmetric_eigen().eigenvalues;
        assert!(
            eigenvalues.iter().all(|v| *v <= 1e-14),
            "l = {l}: {eigenvalues}"
        );
    }
}

#[test]
fn the_operator_of_li_to_ne_is_the_closed_1s_term_in_the_raw_basis() {
    let ctx = Context::new(Some(1), 2 << 30).unwrap();
    let mut worst = 0f64;
    for set in ["lda-sr", "pbe-sr"] {
        for symbol in ["Li", "Be", "B", "C", "N", "O", "F", "Ne"] {
            let data = dataset::read(&ctx, set, symbol);
            let r = data.r.as_slice();
            let size = extent(r, data.core_density.as_slice());
            let from_density: Vec<f64> = data
                .core_density
                .as_slice()
                .iter()
                .map(|n| (2. * PI * n).sqrt())
                .collect();
            let operator = hartree_fock_onsite_channels(&ctx, &data).unwrap();
            for (channel, found) in data.channels.values().zip(&operator) {
                let waves: Vec<Vec<f64>> = channel
                    .ae_waves
                    .iter()
                    .map(|w| w.as_slice().to_vec())
                    .collect();
                let shell = CoreShell {
                    l: 0,
                    occupation: 2.,
                    radial: &from_density,
                };
                let old = core_valence_exchange(r, found.l, &waves, &[shell], size).unwrap();
                let old = raw_basis(channel.vanderbilt.data(), &old);
                let deviation = largest(&(&found.core_exchange - &old)) / largest(&old);
                worst = worst.max(deviation);
                assert!(
                    deviation < 1e-8,
                    "{set}/{symbol} l = {}: {deviation:e}",
                    found.l
                );
            }
        }
    }
    println!("Li-Ne: the operator against the closed-1s route of the stored density, worst {worst:.3e} relative");
}

#[test]
fn silicon_and_copper_carry_their_multi_shell_core_exchange() {
    let ctx = Context::new(Some(1), 2 << 30).unwrap();
    for (set, symbol, electrons) in [
        ("lda-sr", "Si", 10.),
        ("lda-sr", "Cu", 10.),
        ("pbe-sr", "Si", 10.),
    ] {
        let data = dataset::read(&ctx, set, symbol);
        let r = data.r.as_slice();
        let shells = stored(&data);
        assert!(shells.len() > 1, "{symbol} has a multi-shell core");
        let core =
            FrozenCore::from_states(symbol, r, data.core_density.as_slice(), electrons, &shells)
                .unwrap();
        let operator = hartree_fock_onsite_channels(&ctx, &data).unwrap();
        for (channel, found) in data.channels.values().zip(&operator) {
            let waves: Vec<Vec<f64>> = channel
                .ae_waves
                .iter()
                .map(|w| w.as_slice().to_vec())
                .collect();
            let bare = core.exchange(r, found.l, &waves).unwrap();
            // The wiring is the bare term in the raw projector basis.
            let want = raw_basis(channel.vanderbilt.data(), &bare);
            assert!(largest(&(&found.core_exchange - &want)) <= 1e-12 * largest(&want));
            // Attractive and symmetric (the bare term, in the basis of the waves).
            assert!(largest(&(&bare - bare.transpose())) <= 1e-12 * largest(&bare));
            let eigenvalues = bare.clone().symmetric_eigen().eigenvalues;
            assert!(
                eigenvalues.iter().all(|v| *v <= 1e-12),
                "{symbol} l = {}: {eigenvalues}",
                found.l
            );
            // Shell by shell, the multipoles of `(l L l_c)`: the term of one subshell with the
            // `q_c / 2` weight equals the sum of its multipoles, `-(q_c/2) (l L l_c)^2 R^L`.
            let (rows, columns) = (bare.nrows(), bare.ncols());
            let mut by_multipole = DMatrix::zeros(rows, columns);
            let size = extent(r, data.core_density.as_slice());
            for s in &shells {
                let radial: Vec<f64> = s.orbital.iter().zip(r).map(|(u, x)| u / x).collect();
                let pairs: Vec<Vec<f64>> = waves
                    .iter()
                    .map(|w| (0..size).map(|k| w[k] * radial[k]).collect())
                    .collect();
                let (l, lc) = (found.l, s.l as usize);
                let mut line = format!(
                    "{symbol} ({}{}) q = {} channel l = {l}:",
                    s.n,
                    ["s", "p", "d", "f"][lc],
                    s.occupation
                );
                for big_l in l.abs_diff(lc)..=l + lc {
                    let angular = three_j_squared(l, big_l, lc).unwrap();
                    if angular == 0. {
                        continue;
                    }
                    let mut part = DMatrix::zeros(bare.nrows(), bare.ncols());
                    for i in 0..part.nrows() {
                        for j in 0..part.ncols() {
                            part[(i, j)] = -0.5
                                * s.occupation
                                * angular
                                * 0.5
                                * (coulomb(&r[..size], &pairs[i], &pairs[j], big_l)
                                    + coulomb(&r[..size], &pairs[j], &pairs[i], big_l));
                        }
                    }
                    line += &format!("  L = {big_l}: X[0,0] = {:.6e}", part[(0, 0)]);
                    by_multipole += part;
                }
                println!("{line}");
            }
            let gap = largest(&(&bare - &by_multipole)) / largest(&bare);
            println!(
                "{symbol} l = {}: multipole sum against the operator {gap:.2e}",
                found.l
            );
            assert!(gap <= 1e-9, "{symbol} l = {}: {gap:e}", found.l);
            println!(
                "{set}/{symbol} l = {}: X[0,0] = {:.6e} Ha, largest |X| = {:.6e} Ha",
                found.l,
                bare[(0, 0)],
                largest(&bare)
            );
        }
    }
}

#[test]
fn open_core_succeeds_for_hf_while_missing_core_states_are_refused_and_hse06_stays_frozen() {
    let ctx = Context::new(Some(1), 2 << 30).unwrap();
    let mut data = dataset::read(&ctx, "lda-sr", "Si");
    let closed_ops = hartree_fock_onsite_channels(&ctx, &data).unwrap();
    // Open 2p core subshell (5 of 6 electrons) with matching core_density and valence_charge:
    // HF core-valence exchange succeeds and scales linearly with fractional occupancy, while
    // screened hybrid SpeciesTables (HSE06 freeze) still refuses open subshells.
    let mut open_data = dataset::read(&ctx, "lda-sr", "Si");
    open_data.core_states.as_mut().unwrap()[2].occupation = 5.;
    open_data.valence_charge = 5.;
    let r = open_data.r.as_slice().to_vec();
    let open_density: Vec<f64> = (0..r.len())
        .map(|k| {
            open_data
                .core_states
                .as_ref()
                .unwrap()
                .iter()
                .map(|s| s.occupation * s.orbital.as_slice()[k].powi(2) / (4. * PI * r[k].powi(2)))
                .sum()
        })
        .collect();
    open_data.core_density = ctx.copy_slice(&open_density).unwrap();
    let open_ops = hartree_fock_onsite_channels(&ctx, &open_data).unwrap();
    assert_eq!(closed_ops.len(), open_ops.len());
    // Species::from_dataset allows HF (core_refusal is None) while keeping hybrid_core_supported = false.
    let open_species =
        mandacaru_paw::data::Species::from_dataset(&ctx, &open_data, true).unwrap();
    assert!(open_species.core_refusal.is_none());
    assert!(!open_species.hybrid_core_supported);
    let tables_err = mandacaru_paw::species_tables::SpeciesTables::from_record(
        &ctx,
        &open_data,
        mandacaru_paw::onecenter::Basis::Raw,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        tables_err.contains("Si") && tables_err.contains("closed"),
        "{tables_err}"
    );
    // Missing core_states for a nonzero core is still refused by name.
    data.core_states = None;
    let text = hartree_fock_onsite_channels(&ctx, &data)
        .err()
        .unwrap()
        .to_string();
    assert!(
        text.contains("Si") && text.contains("no core states"),
        "{text}"
    );
    // A core-free record needs no states.
    let hydrogen = dataset::read(&ctx, "lda-sr", "H");
    assert!(hartree_fock_onsite_channels(&ctx, &hydrogen).is_ok());
}

/// RHF (Hartree) of `integrals`: the total energy with the nuclear repulsion, and the iterations.
fn rhf_energy(integrals: &mandacaru_molecular::MolecularIntegrals) -> (f64, usize) {
    let n = integrals.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 300,
        ..Default::default()
    };
    let state = integrals
        .mean_field("rhf", [n / 2, n / 2], &options)
        .unwrap();
    assert!(
        state.converged,
        "RHF did not converge in {} iterations",
        state.iterations.len()
    );
    (
        state.electronic_energy + integrals.nuclear,
        state.iterations.len(),
    )
}

/// A molecule in a cubic box on the real atomic basis, for the library's `lda-sr` datasets.
fn in_a_box(
    ctx: &Context,
    atoms: &[(&'static str, [f64; 3])],
    side_angstrom: f64,
    spacing_angstrom: f64,
) -> mandacaru_periodic::setup::PeriodicSetup {
    let bohr = 1. / 0.529177210903;
    let nodes = (side_angstrom / spacing_angstrom).round() as usize;
    paw_supercell_support::molecule_in_a_box(
        ctx,
        atoms,
        nodes as f64 * spacing_angstrom * bohr,
        nodes,
    )
}

#[test]
fn the_molecular_hartree_fock_of_silane_and_dicopper_converges() {
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    let d = 2.8 / 3f64.sqrt();
    let silane = vec![
        ("Si", [0., 0., 0.]),
        ("H", [d, d, d]),
        ("H", [d, -d, -d]),
        ("H", [-d, d, -d]),
        ("H", [-d, -d, d]),
    ];
    let setup = in_a_box(&ctx, &silane, 7., 0.25);
    let (energy, iterations) =
        rhf_energy(&paw_supercell_support::molecular_integrals(&ctx, &setup));
    println!("SiH4 RHF {energy:.8} Ha ({iterations} iterations)");
    assert!(energy.is_finite());
    let copper = vec![("Cu", [-2.3, 0., 0.]), ("Cu", [2.3, 0., 0.])];
    let setup = in_a_box(&ctx, &copper, 8., 0.25);
    let (energy, iterations) =
        rhf_energy(&paw_supercell_support::molecular_integrals(&ctx, &setup));
    println!("Cu2 RHF {energy:.8} Ha ({iterations} iterations)");
    assert!(energy.is_finite());
}

#[test]
fn the_silicon_supercell_builds_its_one_center_operator_and_runs_hartree_fock() {
    use mandacaru_molecular::{periodic::paw::HamiltonianKind, MolecularIntegrals};
    use std::sync::Arc;
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    for mesh in [[1, 1, 1], [2, 1, 1]] {
        let setup = paw_supercell_support::cells_of(
            &ctx,
            "lda-sr",
            false,
            &paw_supercell_support::silicon_cell(),
            1,
            [0.; 3],
        );
        let started = std::time::Instant::now();
        let integrals =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), mesh, None).unwrap();
        assert_eq!(integrals.kind(), HamiltonianKind::PawSupercell);
        let built = started.elapsed().as_secs_f64();
        let (energy, iterations) = rhf_energy(&integrals);
        let cells: usize = mesh.iter().product();
        println!(
            "Si {mesh:?}: {} functions, {} electrons, RHF {:.8} Ha per cell ({iterations} iterations), build {built:.1} s, total {:.1} s",
            integrals.m(),
            integrals.neutral_electrons(),
            energy / cells as f64,
            started.elapsed().as_secs_f64()
        );
    }
}

/// Every cored file of the library, its core states against `FrozenCore::from_states`: the files
/// Hartree-Fock refuses, by element and reason (3.5 s for the 360 cored files of the four sets) (an open subshell, a charge or density mismatch).
#[test]
fn the_library_cores_are_all_accepted_or_refused_by_name() {
    let root = PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"));
    let ctx = Context::new(Some(1), 2 << 30).unwrap();
    let (mut checked, mut refused) = (0usize, Vec::new());
    for set in ["lda-sr", "pbe-sr", "lda-fr", "pbe-fr"] {
        let mut files: Vec<_> = std::fs::read_dir(root.join(set))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "parquet"))
            .collect();
        files.sort();
        for path in files {
            let data = PawDataset::read(&ctx, &path).unwrap();
            let electrons = data.atomic_number as f64 - data.valence_charge;
            if electrons <= 1e-6 {
                continue;
            }
            checked += 1;
            let result = match data.core_states.as_ref() {
                None => Err(format!("{}: no core states", data.symbol)),
                Some(_) => FrozenCore::from_states(
                    &data.symbol,
                    data.r.as_slice(),
                    data.core_density.as_slice(),
                    electrons,
                    &stored(&data),
                )
                .map(|_| ()),
            };
            if let Err(reason) = result {
                refused.push(format!("{set}/{reason}"));
            }
        }
    }
    println!("{checked} cored files checked, {} refused", refused.len());
    for line in &refused {
        println!("REFUSED {line}");
    }
    assert!(refused.is_empty());
}

#[test]
fn screened_core_valence_exchange_matches_analytic_limit_and_monotonically_screens() {
    use mandacaru_paw::core_exchange::screened_core_valence_exchange;
    let ctx = Context::new(Some(1), 512 << 20).unwrap();

    // Normalized radial product of two s-Gaussians:
    // R_c(r) * R_v(r) = sqrt(4*pi) * (a/pi)^(3/2) exp(-a r^2), with q_c = 2, l_c = 0, l = 0, L = 0:
    // X = -(2/2) * 1 * 4*pi * (2/sqrt(pi)) * (sqrt(a/2) - sqrt(1/(2/a + 1/omega^2))).
    let r: Vec<f64> = (0..600).map(|i| 6.0 * i as f64 / 599.0).collect();
    let a = 1.6;
    let gaussian_pair = r
        .iter()
        .map(|&x| (-0.5 * a * x * x).exp())
        .collect::<Vec<_>>();
    // Normalize so int_0^inf R_c(r) R_v(r) r^2 dr = 1 (s-harmonic norm factor 1/sqrt(4 pi) * sqrt(4 pi) = 1 -> radial norm 4 a^(3/2) / sqrt(pi)).
    let norm = (4.0 * a.powf(1.5) / PI.sqrt()).sqrt();
    let shell_r: Vec<f64> = gaussian_pair.iter().map(|v| norm * v).collect();
    let wave: Vec<f64> = gaussian_pair.iter().map(|v| norm * v).collect();
    let core = [CoreShell {
        l: 0,
        occupation: 2.0,
        radial: &shell_r,
    }];
    let waves = vec![wave];
    let bare = core_valence_exchange(&r, 0, &waves, &core, r.len()).unwrap()[(0, 0)];
    let zero_omega =
        screened_core_valence_exchange(&ctx, &r, 0, &waves, &core, r.len(), 0.0).unwrap()[(0, 0)];
    assert!((bare - zero_omega).abs() < 1e-14);

    let tiny_omega = 1e-6;
    let tiny = screened_core_valence_exchange(&ctx, &r, 0, &waves, &core, r.len(), tiny_omega)
        .unwrap()[(0, 0)];
    let exact_tiny_long =
        -(2.0 / PI.sqrt()) * (1.0 / (2.0 / a + 1.0 / (tiny_omega * tiny_omega))).sqrt();
    assert!(((tiny - bare) - (-exact_tiny_long)).abs() < 1e-8);

    let omega = 0.11;
    let hse =
        screened_core_valence_exchange(&ctx, &r, 0, &waves, &core, r.len(), omega).unwrap()[(0, 0)];
    let exact_bare = -(2.0 / PI.sqrt()) * (0.5 * a).sqrt();
    let exact_long = -(2.0 / PI.sqrt()) * (1.0 / (2.0 / a + 1.0 / (omega * omega))).sqrt();
    let exact_short = exact_bare - exact_long;
    assert!((bare - exact_bare).abs() < 5e-5, "{bare} vs {exact_bare}");
    assert!((hse - exact_short).abs() < 5e-5, "{hse} vs {exact_short}");

    // Multi-shell library core (Si & Cu in pbe-sr): symmetric and monotonically screened with omega.
    let root = PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"));
    for symbol in ["O", "Si", "Cu"] {
        let data = PawDataset::read(&ctx, &root.join(format!("pbe-sr/{symbol}.parquet"))).unwrap();
        let electrons = data.atomic_number as f64 - data.valence_charge;
        let frozen = FrozenCore::from_states(
            &data.symbol,
            data.r.as_slice(),
            data.core_density.as_slice(),
            electrons,
            &stored(&data),
        )
        .unwrap();
        for (&l, channel) in &data.channels {
            let waves: Vec<Vec<f64>> = channel
                .ae_waves
                .iter()
                .map(|w| w.as_slice().to_vec())
                .collect();
            let bare_mat = frozen
                .exchange(data.r.as_slice(), l as usize, &waves)
                .unwrap();
            let tiny_mat = frozen
                .screened_exchange(&ctx, data.r.as_slice(), l as usize, &waves, 1e-6)
                .unwrap();
            let hse_mat = frozen
                .screened_exchange(&ctx, data.r.as_slice(), l as usize, &waves, 0.11)
                .unwrap();
            let short_mat = frozen
                .screened_exchange(&ctx, data.r.as_slice(), l as usize, &waves, 1.5)
                .unwrap();
            assert!((&bare_mat - &tiny_mat).norm() < 1e-4);
            assert!((&hse_mat - hse_mat.transpose()).norm() < 1e-13);
            assert!(hse_mat.norm() < bare_mat.norm());
            assert!(short_mat.norm() < hse_mat.norm());
        }
    }
}

/// The screened core-valence exchange as the dense kernel gives it: every level's whole
/// `extent x extent` kernel at once, contracted row by row (the version that needed
/// `8 x levels x extent^2` bytes at once).
fn dense_screened_exchange(
    ctx: &Context,
    r: &[f64],
    l: usize,
    waves: &[Vec<f64>],
    core: &[CoreShell<'_>],
    omega: f64,
) -> DMatrix<f64> {
    use mandacaru_math::spline::simpson_weights;
    use mandacaru_paw::onecenter_radial::long_range_radial_kernel;
    let extent = r.len();
    let mut levels: Vec<usize> = core
        .iter()
        .flat_map(|s| l.abs_diff(s.l)..=l + s.l)
        .collect();
    levels.sort_unstable();
    levels.dedup();
    let kernels = long_range_radial_kernel(ctx, r, r, &levels, omega, None).unwrap();
    let weights: Vec<f64> = simpson_weights(r)
        .unwrap()
        .into_iter()
        .zip(r)
        .map(|(w, &rk)| w * rk * rk)
        .collect();
    let refs = waves.len();
    let mut out = DMatrix::zeros(refs, refs);
    for shell in core {
        let pairs: Vec<Vec<f64>> = waves
            .iter()
            .map(|w| (0..extent).map(|k| w[k] * shell.radial[k]).collect())
            .collect();
        for big_l in l.abs_diff(shell.l)..=l + shell.l {
            let angular = three_j_squared(l, big_l, shell.l).unwrap();
            if angular == 0. {
                continue;
            }
            let factor = -0.5 * shell.occupation * angular;
            let kernel = &kernels[levels.binary_search(&big_l).unwrap()];
            let rows: Vec<Vec<f64>> = pairs
                .iter()
                .map(|pair| {
                    let weighted: Vec<f64> =
                        pair.iter().zip(&weights).map(|(p, w)| p * w).collect();
                    (0..extent)
                        .map(|row| {
                            weights[row]
                                * kernel[row * extent..(row + 1) * extent]
                                    .iter()
                                    .zip(&weighted)
                                    .map(|(k, v)| k * v)
                                    .sum::<f64>()
                        })
                        .collect()
                })
                .collect();
            for i in 0..refs {
                for j in i..refs {
                    let bare = 0.5
                        * (coulomb(r, &pairs[i], &pairs[j], big_l)
                            + coulomb(r, &pairs[j], &pairs[i], big_l));
                    let dot =
                        |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
                    let long = 0.5 * (dot(&pairs[i], &rows[j]) + dot(&pairs[j], &rows[i]));
                    let value = factor * (bare - long);
                    out[(i, j)] += value;
                    if j != i {
                        out[(j, i)] += value;
                    }
                }
            }
        }
    }
    out
}

/// A core as extended as a heavy element's (thousands of radial points, several closed
/// subshells) takes the screened exchange through several blocks of kernel rows; the result is
/// bit for bit the dense kernel's, and the kernel's peak is a block, not `8 x levels x extent^2`.
#[test]
fn the_screened_core_valence_exchange_of_an_extended_core_is_the_dense_kernels_in_blocks() {
    use mandacaru_paw::{
        core_exchange::screened_core_valence_exchange, onecenter_radial::long_range_radial_kernel,
    };
    let extent = 2000;
    let r: Vec<f64> = (0..extent)
        .map(|i| 9. * i as f64 / (extent - 1) as f64)
        .collect();
    let function = |l: usize, a: f64| -> Vec<f64> {
        r.iter()
            .map(|&x| x.powi(l as i32) * (-a * x * x).exp())
            .collect()
    };
    let radials = [function(0, 2.1), function(1, 1.3), function(2, 0.9)];
    let core: Vec<CoreShell<'_>> = radials
        .iter()
        .enumerate()
        .map(|(l, radial)| CoreShell {
            l,
            occupation: (2 * (2 * l + 1)) as f64,
            radial,
        })
        .collect();
    let waves = vec![function(1, 0.5), function(1, 0.2)];
    let omega = 0.11;
    // The dense kernel is 4 levels x 2000^2 x 8 B = 128 MB; the blocked contraction fits a 100 MB
    // context the dense one is refused by.
    let dense = Context::new(Some(1), 512 << 20).unwrap();
    let reference = dense_screened_exchange(&dense, &r, 1, &waves, &core, omega);
    assert_eq!(dense.memory_used(), 0);
    let small = Context::new(Some(1), 100 << 20).unwrap();
    assert!(matches!(
        long_range_radial_kernel(&small, &r, &r, &[0, 1, 2, 3], omega, None),
        Err(mandacaru_math::Error::Budget { .. })
    ));
    let blocked =
        screened_core_valence_exchange(&small, &r, 1, &waves, &core, extent, omega).unwrap();
    assert_eq!(blocked, reference);
    assert_eq!(small.memory_used(), 0);
}

#[test]
fn screened_atom_wires_screened_core_valence_exchange_for_multi_shell_cores() {
    use mandacaru_paw::{
        onecenter::Basis, pair_tables::layout, screened_atom::screened,
        species_tables::SpeciesTables,
    };
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let root = PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"));
    // H (no core), Si (1s2s2p) in both projector bases and Zn (a 3d metal core) in the dual one
    // (its raw basis is the same wiring again; with it the test ran 24.6 s of its 30 s); the single-shell oxygen core is the closed 1s term of
    // `the_operator_of_li_to_ne_is_the_closed_1s_term_in_the_raw_basis`.
    for symbol in ["H", "Si", "Zn"] {
        let data = PawDataset::read(&ctx, &root.join(format!("pbe-sr/{symbol}.parquet"))).unwrap();
        let bases: &[Basis] = if symbol == "Zn" {
            &[Basis::Dual]
        } else {
            &[Basis::Dual, Basis::Raw]
        };
        for &basis in bases {
            let tables = SpeciesTables::from_record(&ctx, &data, basis).unwrap();
            let view = tables.view();
            let projectors = layout(&view);
            let hse = screened(&ctx, &view, &projectors, 0.11).unwrap();
            let tiny = screened(&ctx, &view, &projectors, 1e-6).unwrap();
            if symbol == "H" {
                assert!(hse.core_exchange.amax() == 0.);
                continue;
            }
            assert!(
                hse.core_exchange.amax() > 1e-2,
                "{symbol} should carry non-zero X_cv^SR"
            );
            assert!(
                (&hse.core_exchange - hse.core_exchange.transpose()).amax() < 1e-13,
                "{symbol} {basis:?}: X_cv^SR is symmetric"
            );
            // Core-valence exchange lowers diagonal matrix elements (stored <= 0).
            for (i, p) in projectors.iter().enumerate() {
                if i == 0 || p.m == 0 {
                    assert!(hse.core_exchange[(i, i)] <= 0.);
                }
            }
            // As omega -> 0, ScreenedAtom::core_exchange matches FrozenCore::exchange.
            let core = view.frozen_core.unwrap();
            for (ch_idx, ch) in view.channels.iter().enumerate() {
                let bare = core.exchange(view.knots, ch.l, &ch.ae).unwrap();
                let indices: Vec<usize> = projectors
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.channel == ch_idx && p.m == 0)
                    .map(|(i, _)| i)
                    .collect();
                let block = DMatrix::from_fn(indices.len(), indices.len(), |r, c| {
                    tiny.core_exchange[(indices[r], indices[c])]
                });
                assert!(
                    (&bare - &block).norm() < 1e-4,
                    "{symbol} {basis:?} l={}: {bare} vs {block}",
                    ch.l
                );
            }
            // Polarization with AE core density respects the potential-is-derivative identity.
            let mut d0 = DMatrix::zeros(projectors.len(), projectors.len());
            for (a, pa) in projectors.iter().enumerate() {
                for (b, pb) in projectors.iter().enumerate() {
                    if pa.channel == pb.channel && pa.m == pb.m {
                        d0[(a, b)] = view.channels[pa.channel].reference[(pa.radial, pb.radial)];
                    }
                }
            }
            let p_closed = hse.polarization.evaluate(&ctx, &d0, &d0).unwrap();
            assert!(
                p_closed.energy.abs() < 1e-13,
                "{symbol} closed polarization"
            );
            let p_open = hse
                .polarization
                .evaluate(&ctx, &(&d0 * 1.2), &(&d0 * 0.8))
                .unwrap();
            let p_sum = hse.polarization.evaluate(&ctx, &d0, &d0).unwrap();
            let p_up = hse
                .polarization
                .evaluate(&ctx, &(&d0 * 1.2), &(&d0 * 1.2))
                .unwrap();
            let p_dn = hse
                .polarization
                .evaluate(&ctx, &(&d0 * 0.8), &(&d0 * 0.8))
                .unwrap();
            let expected = 0.5 * (p_up.unpolarized + p_dn.unpolarized) - p_sum.unpolarized;
            assert!(
                (p_open.energy - expected).abs() < 1e-12 * (1. + expected.abs()),
                "{symbol} {basis:?} polarization spin scaling: {} vs {expected}",
                p_open.energy
            );
        }
    }
}

#[test]
fn multi_shell_molecule_hse06_force_is_finite_and_inversion_symmetric() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let root = PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"));
    let si = PawDataset::read(&ctx, &root.join("pbe-sr/Si.parquet")).unwrap();
    let h = PawDataset::read(&ctx, &root.join("pbe-sr/H.parquet")).unwrap();
    // SiH2 at coarse grid (0.45 Bohr): multi-shell 1s2s2p core in HSE06 SCF + analytic force.
    let z0 = 1.9;
    let build = |z_h: f64| {
        let mut arrays = mandacaru_molecular::paw::Arrays::new();
        let species = vec![
            paw_molecular_support::dataset::species(&ctx, &mut arrays, &si),
            paw_molecular_support::dataset::species(&ctx, &mut arrays, &h),
        ];
        paw_molecular_support::molecule(
            &ctx,
            &[14, 1, 1],
            &[[0.0, 0.0, 0.0], [2.1, 0.0, z_h], [-2.1, 0.0, -z0]],
            10.0,
            0.45,
            (species, vec![0, 1, 1], arrays),
            "raw",
            &paw_molecular_support::analytic_shells(&[0, 1]),
        )
    };
    let base = build(z0);
    assert!(
        base.corrections.as_ref().unwrap().hybrid_core_supported,
        "Si multi-shell core must be supported for screened hybrids"
    );
    let opts = mandacaru_molecular::ScfOptions {
        // 1e-8: the difference is over 2e-3 Bohr, so an SCF unconverged by 1e-8 Ha moves it by
        // 5e-6 Ha/Bohr, under the 2e-5 gate (1e-10 took 19 s).
        tolerance: 1e-8,
        max_iterations: 200,
        ..Default::default()
    };
    let state = base.kohn_sham("hse06", [3, 3], false, &opts).unwrap();
    assert!(state.converged, "SiH2 HSE06 did not converge");
    let grad = base.gradient(&state).unwrap();
    // A sanity check, not a finite difference (the screened-hybrid force of the PAW molecule has
    // its finite-difference oracle in `paw_molecular_spin::the_forces_of_an_open_shell_hybrid_are_the_finite_difference_of_the_energy`):
    // Si sits on the inversion center of the molecule, so its force is zero and the two H forces
    // are opposite; the H force is finite and not zero.
    let f = grad.total.as_slice();
    let largest = f.iter().fold(0f64, |m, v| m.max(v.abs()));
    let inversion = (0..3)
        .map(|x| (f[3 + x] + f[6 + x]).abs())
        .fold(0f64, f64::max);
    let silicon = (0..3).map(|x| f[x].abs()).fold(0f64, f64::max);
    println!(
        "SiH2 HSE06 forces {f:?}: H1 + H2 {inversion:.2e}, Si {silicon:.2e}, largest {largest:.3e}"
    );
    assert!(
        f.iter().all(|v| v.is_finite()) && largest > 1e-3,
        "no force"
    );
    assert!(inversion < 1e-5, "H forces are not opposite: {inversion:e}");
    assert!(silicon < 1e-5, "force on the inversion center: {silicon:e}");
}

#[test]
fn open_and_absent_core_run_rhf_uhf_mp2_active_space_and_analytic_forces() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let root = PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"));
    let li_closed = PawDataset::read(&ctx, &root.join("pbe-sr/Li.parquet")).unwrap();
    let h = PawDataset::read(&ctx, &root.join("pbe-sr/H.parquet")).unwrap();

    // Open-core dataset (1s^1 instead of 1s^2, atomic_number = 2, valence_charge = 1.0) so
    // valence_charge still matches v_local (-1/r) and compensation_charge.
    let mut li_open = PawDataset::read(&ctx, &root.join("pbe-sr/Li.parquet")).unwrap();
    li_open.atomic_number = 2;
    li_open.core_states.as_mut().unwrap()[0].occupation = 1.0;
    li_open.valence_charge = 1.0;
    let r = li_open.r.as_slice().to_vec();
    let open_density: Vec<f64> = (0..r.len())
        .map(|k| {
            let u = li_open.core_states.as_ref().unwrap()[0].orbital.as_slice()[k];
            1.0 * u * u / (4. * PI * r[k] * r[k])
        })
        .collect();
    li_open.core_density = ctx.copy_slice(&open_density).unwrap();

    // 1. Fractional occupancy scaling: X_cv(f_c=1) == 0.5 * X_cv(f_c=2) to machine precision.
    let closed_ch = hartree_fock_onsite_channels(&ctx, &li_closed).unwrap();
    let open_ch = hartree_fock_onsite_channels(&ctx, &li_open).unwrap();
    for (c, o) in closed_ch.iter().zip(&open_ch) {
        let diff = (&o.core_exchange - &c.core_exchange * 0.5).abs().max();
        assert!(diff < 1e-14, "open-core X_cv scaling diff: {diff:e}");
    }

    // 2. Build open-core + absent-core (H) molecule and verify RHF, UHF, MP2, active space,
    //    analytic forces (< 1e-6 Ha/Bohr vs central FD), and HSE06 freeze.
    let z0 = 2.5;
    let mut arrays = mandacaru_molecular::paw::Arrays::new();
    let species = vec![
        paw_molecular_support::dataset::species(&ctx, &mut arrays, &li_open),
        paw_molecular_support::dataset::species(&ctx, &mut arrays, &h),
    ];
    let base = paw_molecular_support::molecule(
        &ctx,
        &[2, 1],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, z0]],
        10.0,
        0.40,
        (species, vec![0, 1], arrays),
        "raw",
        &paw_molecular_support::analytic_shells(&[0, 1]),
    );
    assert!(base.corrections.as_ref().unwrap().core_refusal.is_none());
    assert!(!base.corrections.as_ref().unwrap().hybrid_core_supported);

    let opts = ScfOptions {
        tolerance: 1e-12,
        max_iterations: 200,
        ..Default::default()
    };
    // HSE06 must still refuse the open-core dataset.
    let hse_err = base
        .kohn_sham("hse06", [1, 1], false, &opts)
        .err()
        .expect("HSE06 must stay frozen for open cores")
        .to_string();
    assert!(hse_err.contains("closed frozen-core"), "{hse_err}");

    // RHF (1 valence electron on open-core + 1 on H -> [1, 1] neutral closed shell)
    let rhf = base.mean_field("rhf", [1, 1], &opts).unwrap();
    assert!(rhf.converged, "open-core RHF did not converge");
    // UHF
    let uhf = base.mean_field("uhf", [1, 1], &opts).unwrap();
    assert!(uhf.converged, "open-core UHF did not converge");
    // Local MP2 on RHF
    let mp2_opts = mandacaru_molecular::local_correlation::Options::default();
    let mp2 =
        mandacaru_molecular::local_correlation::calculate(&base, &rhf, &[], &mp2_opts).unwrap();
    assert!(mp2.mp2.correlation_energy.is_finite());
    // Active space (VQE/quantum Hamiltonian entry point)
    let active = rhf.active_model(&base, r#"{"orbitals": 2}"#).unwrap();
    assert_eq!(active.particles, [1, 1]);

    // Analytic force vs central FD (< 1e-6 Ha/Bohr) using fixed pivots
    let grad = base.gradient(&rhf).unwrap();
    let analytic = grad.total.as_slice()[3 + 2];
    let step = 5e-4;
    let total_energy = |z: f64| {
        let geom = mandacaru_math::Geometry::new(
            vec![2, 1],
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, z]],
            *base.geometry.cell(),
            base.geometry.pbc(),
            mandacaru_math::LengthUnit::Bohr,
        )
        .unwrap();
        let m = base.at_geometry_with_fixed_pivots(geom).unwrap();
        m.mean_field("rhf", [1, 1], &opts)
            .unwrap()
            .electronic_energy
            + m.nuclear
    };
    let fd = (total_energy(z0 + step) - total_energy(z0 - step)) / (2. * step);
    println!(
        "Li(open)-H RHF z-force: analytic {analytic:+.8}, FD {fd:+.8}, diff {:.2e}",
        (analytic - fd).abs()
    );
    assert!(
        (analytic - fd).abs() < 1e-6,
        "open-core RHF force mismatch: analytic {analytic}, fd {fd}"
    );
}

/// The reference blocks of the GW sphere terms in the scalar of the run: float64 is bit for bit
/// the molecule's own `xc` and core-exchange blocks, float32 follows them to its rounding (printed
/// and bounded), for a closed 1s core, a PBE record and a multi-shell core.
#[test]
fn the_reference_blocks_in_float32_follow_the_molecules_float64_ones_and_float64_is_bitwise() {
    use mandacaru_paw::reference_blocks::reference_blocks;
    let ctx = Context::new(Some(1), 2 << 30).unwrap();
    let (mut worst_xc, mut worst_core) = (0f64, 0f64);
    for (set, symbol) in [("lda-sr", "O"), ("pbe-sr", "O"), ("lda-sr", "Si")] {
        let data = dataset::read(&ctx, set, symbol);
        let molecule = hartree_fock_onsite_channels(&ctx, &data).unwrap();
        let wide = reference_blocks::<f64>(&ctx, &data).unwrap();
        let narrow = reference_blocks::<f32>(&ctx, &data).unwrap();
        assert_eq!(molecule.len(), wide.len());
        for ((m, w), n) in molecule.iter().zip(&wide).zip(&narrow) {
            assert_eq!(m.l, w.l);
            for (a, b) in [(&m.xc, &w.xc), (&m.core_exchange, &w.core_exchange)] {
                assert!(
                    a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{set}/{symbol} l = {}: float64 blocks differ in bits",
                    m.l
                );
            }
            let miss = |a: &DMatrix<f64>, b: &DMatrix<f32>| {
                let scale = a.iter().fold(0f64, |s, v| s.max(v.abs())).max(1e-12);
                a.iter()
                    .zip(b.iter())
                    .fold(0f64, |s, (x, y)| s.max((x - f64::from(*y)).abs()))
                    / scale
            };
            let (xc, core) = (miss(&m.xc, &n.xc), miss(&m.core_exchange, &n.core_exchange));
            worst_xc = worst_xc.max(xc);
            worst_core = worst_core.max(core);
            println!("{set}/{symbol} l = {}: xc {xc:.2e}, core {core:.2e}", m.l);
            assert!(
                xc < 5e-4 && core < 1e-2,
                "{set}/{symbol} l = {}: {xc:e} {core:e}",
                m.l
            );
        }
    }
    println!(
        "float32 reference blocks against float64: xc {worst_xc:.2e}, core exchange {worst_core:.2e} \
         (relative to the largest entry)"
    );
}

/// The species' one-center terms (`Species::from_dataset`): float64 is bit for bit the stored
/// formulas (the reference densities, the radial functional, the trapezoid over the sphere, the
/// constant `core_offset`, the dual basis' blocks, the core exchange), and the float32 species'
/// terms are formed in float32 (every stored value is a float32 number widened) and follow them.
#[test]
fn the_species_one_center_terms_are_float64_bitwise_and_float32_formed_in_float32() {
    use mandacaru_math::radial::integrate;
    use mandacaru_models::spherical::exchange_correlation;
    use mandacaru_paw::data::Species;
    let ctx = Context::new(Some(1), 2 << 30).unwrap();
    let rounds = |x: f64| f64::from(x as f32) == x;
    for (set, symbol) in [("lda-sr", "O"), ("pbe-sr", "O"), ("lda-sr", "Si")] {
        let ds = dataset::read(&ctx, set, symbol);
        let r = ds.r.as_slice();
        let n = r.len();
        // The stored formulas.
        let mut all = ds.core_density.as_slice().to_vec();
        for (&l, channel) in &ds.channels {
            if l >= 8 {
                continue;
            }
            for (i, wave) in channel.ae_waves.iter().enumerate() {
                for k in 0..n {
                    all[k] +=
                        channel.occupations.data()[i] * wave.as_slice()[k].powi(2) / (4. * PI);
                }
            }
        }
        let core = if ds.nlcc.applied {
            ds.smooth_core_density.as_slice().to_vec()
        } else {
            vec![0.; n]
        };
        let smooth: Vec<f64> = ds
            .valence_density
            .as_slice()
            .iter()
            .zip(&core)
            .map(|(a, b)| a + b)
            .collect();
        let xc = |density: &[f64]| {
            exchange_correlation(&ctx, r, density, &ds.xc, ds.relativistic_exchange).unwrap()
        };
        let (ae_xc, ps_xc, bare) = (xc(&all), xc(&smooth), xc(ds.valence_density.as_slice()));
        let weigh = |potential: &[f64]| {
            integrate(
                r,
                &(0..n)
                    .map(|k| {
                        4. * PI * r[k].powi(2) * ds.valence_density.as_slice()[k] * potential[k]
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let offset = bare.energy - weigh(bare.potential.as_slice()) - ps_xc.energy
            + weigh(ps_xc.potential.as_slice());
        let wide = Species::from_dataset(&ctx, &ds, false).unwrap();
        assert_eq!(
            wide.dft_constant.to_bits(),
            (ds.one_center_energy + offset).to_bits(),
            "{set}/{symbol}: dft constant"
        );
        assert!(wide
            .xc_reference
            .all_electron
            .iter()
            .zip(&all)
            .chain(wide.xc_reference.smooth.iter().zip(&smooth))
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let inside = wide.xc_reference.inside;
        let frozen = wide.frozen_core.as_ref();
        for channel in &wide.channels {
            // The dual basis: the transform is the identity, the waves are the stored ones.
            let refs = channel.ae.len();
            let mut vx = DMatrix::zeros(refs, refs);
            for i in 0..refs {
                for j in 0..refs {
                    let values: Vec<f64> = (0..inside)
                        .map(|k| {
                            (ae_xc.potential.as_slice()[k] * channel.ae[i][k] * channel.ae[j][k]
                                - ps_xc.potential.as_slice()[k]
                                    * channel.ps[i][k]
                                    * channel.ps[j][k])
                                * r[k].powi(2)
                        })
                        .collect();
                    vx[(i, j)] = integrate(&r[..inside], &values).unwrap();
                }
            }
            let identity = DMatrix::<f64>::identity(refs, refs);
            let expected = &identity * vx * identity.transpose();
            assert!(
                channel
                    .xc
                    .iter()
                    .zip(expected.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{set}/{symbol} l = {}: dual xc block",
                channel.l
            );
            if let Some(core) = frozen {
                let x = core.exchange(r, channel.l, &channel.ae).unwrap();
                let expected = &identity * x * identity.transpose();
                assert!(channel
                    .core_exchange
                    .iter()
                    .zip(expected.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        // Float32: the same terms, formed in float32.
        let narrow = Species::from_dataset_in::<f32>(&ctx, &ds, false, None).unwrap();
        assert!(narrow.xc_reference.all_electron.iter().all(|x| rounds(*x)));
        let (mut xc_miss, mut core_miss) = (0f64, 0f64);
        for (a, b) in wide.channels.iter().zip(&narrow.channels) {
            assert!(b
                .xc
                .iter()
                .chain(b.core_exchange.iter())
                .all(|x| rounds(*x)));
            let miss = |p: &DMatrix<f64>, q: &DMatrix<f64>| {
                let scale = p.iter().fold(0f64, |s, v| s.max(v.abs())).max(1e-12);
                (p - q).iter().fold(0f64, |s, v| s.max(v.abs())) / scale
            };
            xc_miss = xc_miss.max(miss(&a.xc, &b.xc));
            core_miss = core_miss.max(miss(&a.core_exchange, &b.core_exchange));
        }
        let constant = (narrow.dft_constant - wide.dft_constant).abs();
        println!(
            "{set}/{symbol}: float32 species xc {xc_miss:.2e}, core exchange {core_miss:.2e}, \
             dft constant {constant:.2e} Ha ({:.6})",
            wide.dft_constant
        );
        assert!(
            xc_miss < 5e-4 && core_miss < 1e-2 && constant < 1e-3,
            "{set}/{symbol}"
        );
    }
}

/// The species' derived terms in the scalar of the calculation (`Species::from_dataset_in`, the
/// one-center terms `build_in` and the Hartree-Fock channels `hartree_fock_onsite_channels_in`):
/// float64 is bit for bit the float64 route, and the float32 ones are float32 numbers (widened
/// where stored) that follow it, in the raw projector basis and in the dual one.
#[test]
fn the_one_center_terms_of_a_species_are_formed_in_the_calculations_scalar() {
    use mandacaru_paw::atom_terms::{
        build, build_in, hartree_fock_onsite_channels, hartree_fock_onsite_channels_in,
    };
    use mandacaru_paw::data::Species;
    let ctx = Context::new(Some(1), 2 << 30).unwrap();
    let rounds = |x: f64| f64::from(x as f32) == x;
    let miss = |p: &DMatrix<f64>, q: &DMatrix<f64>| {
        let scale = p.iter().fold(0f64, |s, v| s.max(v.abs())).max(1e-12);
        (p - q).iter().fold(0f64, |s, v| s.max(v.abs())) / scale
    };
    for (set, symbol, raw) in [
        ("lda-sr", "O", true),
        ("lda-sr", "O", false),
        ("lda-sr", "Si", true),
    ] {
        let ds = dataset::read(&ctx, set, symbol);
        let wide = Species::from_dataset_in::<f64>(&ctx, &ds, raw, None).unwrap();
        let narrow = Species::from_dataset_in::<f32>(&ctx, &ds, raw, None).unwrap();
        let (mut matrices, mut waves, mut core) = (0f64, 0f64, 0f64);
        // The frozen core is read in the calculation's scalar and is refused where float64
        // accepts it never: the same support, the same core-valence exchange to its rounding.
        assert_eq!(
            wide.frozen_core.is_some(),
            narrow.frozen_core.is_some(),
            "{set}/{symbol} raw={raw}: {:?} against {:?}",
            wide.core_refusal,
            narrow.core_refusal
        );
        if let (Some(a), Some(b)) = (&wide.frozen_core, &narrow.frozen_core) {
            println!(
                "{set}/{symbol} raw={raw}: core extent {} against {}",
                a.extent(),
                b.extent()
            );
        }
        for (a, b) in wide.channels.iter().zip(&narrow.channels) {
            core = core.max(miss(&a.core_exchange, &b.core_exchange));
            for (p, q) in [
                (&a.coupling, &b.coupling),
                (&a.overlap, &b.overlap),
                (&a.reference, &b.reference),
            ] {
                // The reference matrix is the file's values rounded once; where that rounding
                // leaves an eigenvalue below zero (a zero occupation) the negative eigenvalues
                // are set to zero (`positive_in`), so its entries are then no longer float32
                // numbers but the matrix is positive to the float64 refusal bound.
                let positive = nalgebra::SymmetricEigen::new(q.clone())
                    .eigenvalues
                    .iter()
                    .all(|o| *o >= -1e-10);
                let held =
                    q.iter().all(|x| rounds(*x)) || (std::ptr::eq(q, &b.reference) && positive);
                assert!(held, "{set}/{symbol} raw={raw}");
                if std::ptr::eq(q, &b.reference) {
                    let lowest = |m: &DMatrix<f64>| {
                        nalgebra::SymmetricEigen::new(m.clone())
                            .eigenvalues
                            .iter()
                            .fold(f64::MAX, |lo, o| lo.min(*o))
                    };
                    let rounded = p.map(|x| f64::from(x as f32));
                    println!(
                        "{set}/{symbol} raw={raw}: lowest eigenvalue of the reference: float64 \
                         {:.3e}, float64 rounded to float32 {:.3e}, float32 species {:.3e}",
                        lowest(p),
                        lowest(&rounded),
                        lowest(q)
                    );
                }
                matrices = matrices.max(miss(p, q));
            }
            assert!(b.ae.iter().chain(b.ps.iter()).flatten().all(|x| rounds(*x)));
            for (p, q) in a.ae.iter().zip(&b.ae).chain(a.ps.iter().zip(&b.ps)) {
                let scale = p.iter().fold(0f64, |s, v| s.max(v.abs())).max(1e-12);
                let off = p.iter().zip(q).fold(0f64, |s, (x, y)| s.max((x - y).abs()));
                waves = waves.max(off / scale);
            }
        }
        // The terms: float64 through `build_in` is `build`, float32 is formed in float32.
        let reference = build(&ctx, &wide).unwrap();
        let again = build_in::<f64>(&ctx, &wide).unwrap();
        assert!(reference
            .coupling
            .iter()
            .zip(again.coupling.iter())
            .chain(
                reference
                    .ks_difference
                    .iter()
                    .zip(again.ks_difference.iter())
            )
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let low = build_in::<f32>(&ctx, &narrow).unwrap();
        assert!(low
            .coupling
            .iter()
            .chain(low.overlap.iter())
            .chain(low.ks_difference.iter())
            .all(|x| x.is_finite()));
        let widen = |m: &DMatrix<f32>| m.map(f64::from);
        let coupling = miss(&reference.coupling, &widen(&low.coupling));
        let overlap = miss(&reference.overlap, &widen(&low.overlap));
        let multipoles = reference
            .multipoles
            .iter()
            .zip(&low.multipoles)
            .fold(0f64, |m, (a, b)| m.max(miss(&a.block, &widen(&b.block))));
        println!(
            "{set}/{symbol} raw={raw}: float32 species matrices {matrices:.2e}, waves {waves:.2e}, core exchange {core:.2e}, \
             one-center coupling {coupling:.2e}, overlap {overlap:.2e}, multipoles {multipoles:.2e}"
        );
        assert!(matrices < 5e-4 && waves < 5e-4, "{set}/{symbol}");
        // The smooth waves are Bessel sums with cancelling coefficients, formed in float32 here;
        // the multipole blocks read their difference to the all-electron waves.
        assert!(
            coupling < 2e-3 && overlap < 5e-4 && multipoles < 5e-4,
            "{set}/{symbol}"
        );
        // The Hartree-Fock channels follow the same way.
        if raw {
            let a = hartree_fock_onsite_channels(&ctx, &ds).unwrap();
            let b = hartree_fock_onsite_channels_in::<f64>(&ctx, &ds).unwrap();
            let c = hartree_fock_onsite_channels_in::<f32>(&ctx, &ds).unwrap();
            // The channel is a difference of terms as large as the dataset's own coupling:
            // its error is read against that scale.
            let scale = wide
                .channels
                .iter()
                .flat_map(|ch| ch.coupling.iter())
                .fold(0f64, |m, v| m.max(v.abs()));
            let mut worst = 0f64;
            for ((x, y), z) in a.iter().zip(&b).zip(&c) {
                assert!(x
                    .onsite
                    .iter()
                    .zip(y.onsite.iter())
                    .all(|(p, q)| p.to_bits() == q.to_bits()));
                let off = (&x.onsite - widen(&z.onsite))
                    .iter()
                    .fold(0f64, |m, v| m.max(v.abs()));
                worst = worst.max(off / scale);
            }
            println!("{set}/{symbol}: float32 Hartree-Fock one-center channels {worst:.2e} of the coupling");
            assert!(worst < 1e-3, "{set}/{symbol}");
        }
    }
}

/// The squared 3j symbol of the core exchange in float32 (the Wigner symbol squared, no factorial
/// formed) against the binomial formula of float64, over every triangle up to `l = 12`.
#[test]
fn the_float32_squared_three_j_symbol_follows_the_float64_one() {
    use mandacaru_paw::onecenter_radial::three_j_squared_in;
    let (mut worst, mut count) = (0f64, 0);
    for a in 0..=12usize {
        for b in 0..=12usize {
            for c in 0..=12usize {
                let wide = three_j_squared(a, b, c).unwrap();
                let bits: f64 = three_j_squared_in::<f64>(a, b, c).unwrap();
                assert_eq!(bits.to_bits(), wide.to_bits(), "float64 at ({a}, {b}, {c})");
                let narrow: f32 = three_j_squared_in(a, b, c).unwrap();
                worst = worst.max((f64::from(narrow) - wide).abs());
                count += 1;
            }
        }
    }
    println!("float32 squared 3j over {count} triples: largest difference {worst:.2e}");
    assert!(worst < 1e-6, "{worst:.2e}");
}
