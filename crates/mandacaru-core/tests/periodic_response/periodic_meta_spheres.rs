//! The sphere terms of an r2SCAN crystal on PBE records: the setup reads the records with r2SCAN
//! spheres (`mandacaru_paw::meta_sphere`), so the energy, the analytic stress and the spinor
//! route are those of the meta-GGA's own one-center terms. A record marked as already shifted by
//! nothing stands for the file's own PBE spheres, the other side of each comparison. Needs
//! `MANDACARU_PAW_PATH`.
use crate::setup_shells_support;
use crate::setup_support;

use mandacaru_paw::{meta_sphere::SphereShift, record::PawDataset};
use mandacaru_periodic::{
    response::Response,
    setup::parse::{create_setup, AtomSpec, SetupInput},
    solver::Options,
    Crystal,
};
use nalgebra::Matrix3;
use setup_shells_support::{context, dataset};
use std::sync::Arc;

/// `record` marked as read for r2SCAN without any change: its spheres stay the file's PBE ones.
fn pbe_spheres(ctx: &mandacaru_math::Context, record: &PawDataset) -> PawDataset {
    let nothing = SphereShift {
        blocks: record
            .channels
            .iter()
            .map(|(l, c)| {
                let side = c.occupations.data().len();
                (*l, nalgebra::DMatrix::zeros(side, side))
            })
            .collect(),
        constant: 0.,
    };
    record.with_sphere_shift(ctx, &nothing, "r2scan").unwrap()
}

/// Silicon at lattice scale `scale` on the `pbe-sr` record with r2SCAN spheres, or (`pbe`) with
/// the file's own.
fn silicon(scale: f64, pbe: bool) -> Crystal {
    let ctx = context();
    let path = std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap())
        .join("pbe-sr")
        .join("Si.parquet");
    let digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &path).unwrap();
    let h = 5.13 * scale;
    let atom = |fractional: [f64; 3]| AtomSpec {
        species: 0,
        symbol: "Si".into(),
        fractional,
        moment: 0.,
    };
    let confined = std::collections::BTreeMap::from([(
        "Si".to_string(),
        serde_json::json!({"zetas": 1, "polarizations": 0, "cutoff": "auto", "energy_shift": 2.0}),
    )]);
    let input = SetupInput {
        mesh: None,
        recipes: Some(confined),
        projector_basis: "raw".into(),
        lattice: Matrix3::from_row_slice(&[0., h, h, h, 0., h, h, h, 0.]),
        grid_shape: [8, 8, 8],
        atoms: vec![atom([0.; 3]), atom([0.24; 3])],
        kpoints_frac: vec![[0.; 3]],
        weights: vec![1.],
        functional: "r2scan".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: Some(4.5),
        sigma: Some(0.8),
        dataset_files: Some(vec![(path.to_string_lossy().into_owned(), digest)]),
        hubbard_u: None,
        charge: None,
    };
    let record = dataset(&ctx, "pbe-sr", "Si");
    let record = if pbe {
        pbe_spheres(&ctx, &record)
    } else {
        record
    };
    create_setup(&ctx, input, vec![Arc::new(record)])
        .unwrap()
        .build(&ctx)
        .unwrap()
}

fn energy(crystal: &Crystal) -> f64 {
    let state = crystal.solve(&Options::default()).unwrap();
    assert!(state.converged);
    state.energy
}

/// The spheres of the r2SCAN crystal are r2SCAN: the energy is not the one with the file's PBE
/// spheres, the compressed crystal is under positive pressure, the pressure rises with the
/// compression, and the analytic stress is the slope of the energy in the volume.
#[test]
fn an_r2scan_crystal_has_r2scan_spheres_and_a_stress_that_is_the_slope_of_its_energy() {
    let plain = energy(&silicon(1.0, true));
    let crystal = silicon(1.0, false);
    let state = crystal.solve(&Options::default()).unwrap();
    assert!(state.converged);
    println!(
        "Si r2SCAN: PBE spheres {plain:.8} Ha, r2SCAN spheres {:.8} Ha",
        state.energy
    );
    assert!((state.energy - plain).abs() > 1e-5);

    let pressure = |scale: f64| {
        let c = silicon(scale, false);
        let s = c.solve(&Options::default()).unwrap();
        assert!(s.converged);
        let stress = Response::new(&c).unwrap().stress(&c, &s).unwrap();
        (stress.pressure(), stress.volume, stress.sigma)
    };
    let (p_squeezed, _, _) = pressure(0.97);
    let (p_rest, volume, sigma) = pressure(1.0);
    println!("pressure: {p_squeezed:.6e} (scale 0.97), {p_rest:.6e} (scale 1.0) Ha/Bohr^3");
    assert!(p_squeezed > p_rest, "squeezing did not raise the pressure");
    assert!(
        p_squeezed > 0.,
        "a compressed crystal is under positive pressure"
    );
    // dE/d(scale) = -3 P V / scale for an isotropic scaling of the cell.
    let eps = 2e-3;
    let slope =
        (energy(&silicon(1. + eps, false)) - energy(&silicon(1. - eps, false))) / (2. * eps);
    let analytic = volume * (sigma[0][0] + sigma[1][1] + sigma[2][2]);
    println!("trace of the stress times the volume {analytic:.6e}, energy slope {slope:.6e}");
    assert!((analytic - slope).abs() / volume < 1e-4);
}

/// The spinor crystal on the fully relativistic record reads the same r2SCAN spheres: a hydrogen
/// atom in a box on `pbe-fr` has an energy of its own against the file's PBE spheres.
#[test]
fn a_spinor_r2scan_crystal_on_a_fully_relativistic_record_has_r2scan_spheres() {
    let ctx = context();
    let mut spec = setup_support::fixture_spec("h_spin_lda");
    spec.library = "pbe-fr";
    spec.spin = false;
    spec.spinor = true;
    spec.functional = "r2scan";
    let solve = |pbe: bool| {
        let (input, datasets) = spec.input(&ctx);
        let datasets: Vec<Arc<PawDataset>> = if pbe {
            datasets
                .iter()
                .map(|d| Arc::new(pbe_spheres(&ctx, d)))
                .collect()
        } else {
            datasets
        };
        let crystal = create_setup(&ctx, input, datasets)
            .unwrap()
            .build(&ctx)
            .unwrap();
        let state = crystal.solve(&Options::default()).unwrap();
        assert!(state.converged);
        state.energy
    };
    let (plain, meta) = (solve(true), solve(false));
    println!("spinor H r2SCAN: PBE spheres {plain:.8} Ha, r2SCAN spheres {meta:.8} Ha");
    assert!(meta.is_finite() && (meta - plain).abs() > 1e-6);
}

/// A saved r2SCAN crystal reloads with the same r2SCAN spheres (the snapshot reads the records
/// again and shifts them once): the reloaded crystal's energy is the original's.
#[test]
fn a_reloaded_r2scan_crystal_has_the_spheres_of_the_one_that_was_saved() {
    let ctx = context();
    let crystal = silicon(1.0, false);
    let saved = energy(&crystal);
    let path = std::env::temp_dir().join(format!(
        "mandacaru-meta-spheres-{}.json",
        std::process::id()
    ));
    crystal.save(path.to_str().unwrap()).unwrap();
    let reloaded = Crystal::load(&ctx, path.to_str().unwrap());
    std::fs::remove_file(&path).unwrap();
    let again = energy(&reloaded.unwrap());
    println!("saved {saved:.10} Ha, reloaded {again:.10} Ha");
    assert!((saved - again).abs() < 1e-9, "{saved} vs {again}");
    // The file's own PBE spheres give another energy: the reload did not fall back to them.
    assert!((again - energy(&silicon(1.0, true))).abs() > 1e-5);
}
