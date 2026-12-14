//! The kinetic-energy densities of the generator (`generate::tau`, G4-4): their integral is the
//! kinetic energy of the orbitals, and an occupied orbital adds in proportion to its electrons.
use mandacaru_paw::generate::tau::{kinetic_density, kinetic_energy, Orbital};

fn mesh() -> Vec<f64> {
    (1..=6000).map(|i| i as f64 * 0.01).collect()
}

/// Hydrogenic 1s and 2p radial functions of nuclear charge `z`.
fn hydrogenic(r: &[f64], z: f64) -> (Vec<f64>, Vec<f64>) {
    let s = r
        .iter()
        .map(|x| 2. * z.powf(1.5) * (-z * x).exp())
        .collect();
    let p = r
        .iter()
        .map(|x| z.powf(1.5) / (2. * 6f64.sqrt()) * z * x * (-z * x / 2.).exp())
        .collect();
    (s, p)
}

#[test]
fn the_integral_of_tau_is_the_kinetic_energy_of_the_orbitals() {
    let r = mesh();
    let z = 3.;
    let (s, p) = hydrogenic(&r, z);
    // <T> = Z^2 / 2 for 1s and Z^2 / 8 for 2p.
    let one_s = kinetic_density(
        &r,
        &[Orbital {
            l: 0,
            electrons: 1.,
            radial: &s,
        }],
    )
    .unwrap();
    let t_s = kinetic_energy(&r, &one_s);
    assert!((t_s - z * z / 2.).abs() < 2e-3, "1s: {t_s}");
    let two_p = kinetic_density(
        &r,
        &[Orbital {
            l: 1,
            electrons: 1.,
            radial: &p,
        }],
    )
    .unwrap();
    let t_p = kinetic_energy(&r, &two_p);
    assert!((t_p - z * z / 8.).abs() < 2e-3, "2p: {t_p}");
    // Two orbitals with their electrons add: 2 electrons in 1s and 3 in 2p.
    let both = kinetic_density(
        &r,
        &[
            Orbital {
                l: 0,
                electrons: 2.,
                radial: &s,
            },
            Orbital {
                l: 1,
                electrons: 3.,
                radial: &p,
            },
        ],
    )
    .unwrap();
    let total = kinetic_energy(&r, &both);
    assert!((total - (2. * t_s + 3. * t_p)).abs() < 1e-9, "{total}");
    assert!(
        both.iter().all(|t| *t >= 0.),
        "tau is not negative anywhere"
    );
}

#[test]
fn an_orbital_off_the_mesh_is_refused() {
    let r = mesh();
    let short = vec![0.; r.len() - 1];
    assert!(kinetic_density(
        &r,
        &[Orbital {
            l: 0,
            electrons: 1.,
            radial: &short
        }]
    )
    .is_err());
}
