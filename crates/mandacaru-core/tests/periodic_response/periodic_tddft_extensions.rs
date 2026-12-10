//! TD-DFT extension verification tests (Wave TD-1):
//! 1. Collinear spin-polarized (`spins=2`) frequency-domain `kernel="adiabatic"` matches `spins=1`
//!    on a non-magnetic insulator (bulk diamond C).
//! 2. Meta-GGA (`r2scan`) frequency-domain `kernel="adiabatic"` runs cleanly on bulk diamond C.

use mandacaru_math::{smearing::Smearing, Context, C64};
use mandacaru_paw::{digest::dataset_content_sha256, record::PawDataset};
use mandacaru_periodic::{
    bloch_mesh::{MeshIndex, Sampler},
    optics::{
        bse::{self, Spin},
        dielectric::{dielectric, Kernel, Request},
        eels::{eels_spectrum, EelsRequest},
        realtime::{prepare, Formulation, Request as RealTimeRequest},
    },
    setup::parse::{create_setup, AtomSpec, SetupInput},
    solver::Options,
};
use nalgebra::Matrix3;
use std::sync::Arc;

fn diamond_solve(
    ctx: &Context,
    functional: &str,
    spin: bool,
) -> (
    Arc<mandacaru_periodic::setup::PeriodicSetup>,
    Arc<mandacaru_periodic::Crystal>,
    Arc<mandacaru_periodic::PeriodicResult>,
) {
    let a = 6.74;
    let lattice = Matrix3::new(
        0.0,
        0.5 * a,
        0.5 * a,
        0.5 * a,
        0.0,
        0.5 * a,
        0.5 * a,
        0.5 * a,
        0.0,
    );
    let atoms = vec![
        AtomSpec {
            species: 0,
            symbol: "C".into(),
            fractional: [0.0, 0.0, 0.0],
            moment: 0.0,
        },
        AtomSpec {
            species: 0,
            symbol: "C".into(),
            fractional: [0.25, 0.25, 0.25],
            moment: 0.0,
        },
    ];
    let paw_root = std::env::var("MANDACARU_PAW_PATH").unwrap_or_else(|_| {
        "/Users/leseixas/Dropbox/Repositories/seixas-research/mandacaru-paw-v3".into()
    });
    let paw_path = std::path::PathBuf::from(paw_root).join("pbe-sr/C.parquet");
    let digest = dataset_content_sha256(ctx, &paw_path).unwrap();
    let path_str = paw_path.to_string_lossy().into_owned();
    let c_ds = Arc::new(PawDataset::read(ctx, &paw_path).unwrap());
    let input = SetupInput {
        lattice,
        grid_shape: [12, 12, 12],
        atoms,
        kpoints_frac: Vec::new(),
        weights: Vec::new(),
        mesh: Some(([2, 2, 2], true)),
        functional: functional.into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(vec![(path_str.clone(), digest.clone()), (path_str, digest)]),
        hubbard_u: None,
        charge: None,
        recipes: None,
        projector_basis: "raw".into(),
    };
    let setup = Arc::new(create_setup(ctx, input, vec![c_ds]).unwrap());
    let crystal = Arc::new(setup.build(ctx).unwrap());
    let result = Arc::new(
        crystal
            .solve(&Options {
                tolerance: 1e-7,
                density_tolerance: 1e-5,
                width: 1e-4,
                ..Options::default()
            })
            .unwrap(),
    );
    assert!(
        result.converged,
        "Diamond ({functional}, spin={spin}) SCF did not converge"
    );
    (setup, crystal, result)
}

#[test]
fn diamond_spin_polarized_adiabatic_matches_unpolarized() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (s1, c1, r1) = diamond_solve(&ctx, "pbe", false);
    let (s2, c2, r2) = diamond_solve(&ctx, "pbe", true);

    let mesh = MeshIndex::new([2, 2, 2], [0.0; 3]).unwrap();
    let freqs = vec![0.05, 0.12, 0.20];
    let req = Request::new(freqs.clone(), 0.01, Kernel::Adiabatic);

    let eps1 = dielectric(&Sampler::new(&c1, &r1, &s1).unwrap(), &mesh, &req).unwrap();
    let eps2 = dielectric(&Sampler::new(&c2, &r2, &s2).unwrap(), &mesh, &req).unwrap();

    let iso1 =
        (eps1.static_tensor[0][0] + eps1.static_tensor[1][1] + eps1.static_tensor[2][2]) / 3.0;
    let iso2 =
        (eps2.static_tensor[0][0] + eps2.static_tensor[1][1] + eps2.static_tensor[2][2]) / 3.0;
    println!("Diamond PBE adiabatic static eps_iso: spins=1 -> {iso1:.6}, spins=2 -> {iso2:.6}");
    assert!(
        (iso1 - iso2).abs() < 1e-5,
        "spins=2 adiabatic static eps {iso2} != spins=1 {iso1}"
    );

    for (i, w) in freqs.iter().enumerate() {
        let e1: C64 = eps1.tensor[i][0][0];
        let e2: C64 = eps2.tensor[i][0][0];
        assert!(
            (e1 - e2).norm() < 1e-5,
            "mismatch at w={w}: spins=1 {e1:?} vs spins=2 {e2:?}"
        );
    }
}

#[test]
fn diamond_r2scan_adiabatic_dielectric() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (s, c, r) = diamond_solve(&ctx, "r2scan", false);
    let mesh = MeshIndex::new([2, 2, 2], [0.0; 3]).unwrap();
    let freqs = vec![0.05, 0.12, 0.18];

    let eps_rpa = dielectric(
        &Sampler::new(&c, &r, &s).unwrap(),
        &mesh,
        &Request::new(freqs.clone(), 0.01, Kernel::Hartree),
    )
    .unwrap();
    let eps_alda = dielectric(
        &Sampler::new(&c, &r, &s).unwrap(),
        &mesh,
        &Request::new(freqs, 0.01, Kernel::Adiabatic),
    )
    .unwrap();

    let iso_rpa =
        (eps_rpa.static_tensor[0][0] + eps_rpa.static_tensor[1][1] + eps_rpa.static_tensor[2][2])
            / 3.0;
    let iso_alda = (eps_alda.static_tensor[0][0]
        + eps_alda.static_tensor[1][1]
        + eps_alda.static_tensor[2][2])
        / 3.0;
    println!("Diamond r2SCAN static eps_iso: Hartree={iso_rpa:.4}, Adiabatic={iso_alda:.4}");
    assert!(iso_alda > 2.0 && iso_alda.is_finite());
    assert!(
        (iso_alda - iso_rpa).abs() > 1e-3,
        "r2SCAN adiabatic f_xc should shift static eps from RPA"
    );
}

#[test]
fn diamond_hse06_hybrid_adiabatic_tda_and_casida() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (s, c, r) = diamond_solve(&ctx, "hse06", false);
    let mesh = MeshIndex::new([2, 2, 2], [0.0; 3]).unwrap();
    let freqs = vec![0.05, 0.15, 0.25];
    let sampler = Sampler::new(&c, &r, &s).unwrap();

    let eps_rpa = dielectric(
        &sampler,
        &mesh,
        &Request::new(freqs.clone(), 0.01, Kernel::Hartree),
    )
    .unwrap();
    let eps_hyb = dielectric(
        &sampler,
        &mesh,
        &Request::new(freqs, 0.01, Kernel::Adiabatic),
    )
    .unwrap();

    let iso_rpa =
        (eps_rpa.static_tensor[0][0] + eps_rpa.static_tensor[1][1] + eps_rpa.static_tensor[2][2])
            / 3.0;
    let iso_hyb =
        (eps_hyb.static_tensor[0][0] + eps_hyb.static_tensor[1][1] + eps_hyb.static_tensor[2][2])
            / 3.0;
    println!("Diamond HSE06 static eps_iso: RPA={iso_rpa:.4}, Hybrid-Adiabatic(TDA)={iso_hyb:.4}");
    assert!(
        iso_hyb > iso_rpa,
        "attractive hybrid exact-exchange kernel (-a_x K_HF) must enhance static dielectric constant (got {iso_hyb} <= {iso_rpa})"
    );

    // Check both TDA (coupling=false) and Casida (coupling=true) excitation operators
    let mut req_tda = bse::Request::new(Kernel::Adiabatic, Spin::Singlet);
    req_tda.window = Some((4, 4));
    req_tda.cutoff = 1.5;
    let op_tda = bse::operator(&sampler, &mesh, &req_tda).unwrap();
    let ex_tda = op_tda.lowest(3, 1e-6, 40).unwrap();

    let mut req_cas = req_tda;
    req_cas.coupling = true;
    let op_cas = bse::operator(&sampler, &mesh, &req_cas).unwrap();
    let ex_cas = op_cas.lowest(3, 1e-6, 40).unwrap();

    println!(
        "Diamond HSE06 lowest singlet (eV): TDA={:.3}, Casida={:.3}",
        ex_tda.energies[0] * 27.211386245988,
        ex_cas.energies[0] * 27.211386245988
    );
    assert!(ex_tda.energies[0] > 0.0 && ex_cas.energies[0] > 0.0);
    assert!(
        ex_cas.energies[0] <= ex_tda.energies[0] + 1e-5,
        "Casida coupling should lower or match TDA lowest pole"
    );
}

#[test]
fn diamond_pbe0_global_hybrid_adiabatic() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (s, c, r) = diamond_solve(&ctx, "pbe0", false);
    let mesh = MeshIndex::new([2, 2, 2], [0.0; 3]).unwrap();
    let sampler = Sampler::new(&c, &r, &s).unwrap();

    let eps_pbe0 = dielectric(
        &sampler,
        &mesh,
        &Request::new(vec![0.10], 0.01, Kernel::Adiabatic),
    )
    .unwrap();
    let iso = (eps_pbe0.static_tensor[0][0]
        + eps_pbe0.static_tensor[1][1]
        + eps_pbe0.static_tensor[2][2])
        / 3.0;
    println!("Diamond PBE0 Hybrid-Adiabatic static eps_iso={iso:.4}");
    assert!(iso > 2.0 && iso.is_finite());
}

#[test]
fn al_fcc_metal_drude_and_realtime() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let a = 7.65; // fcc Al ~4.05 A
    let lattice = Matrix3::new(
        0.0,
        0.5 * a,
        0.5 * a,
        0.5 * a,
        0.0,
        0.5 * a,
        0.5 * a,
        0.5 * a,
        0.0,
    );
    let atoms = vec![AtomSpec {
        species: 0,
        symbol: "Al".into(),
        fractional: [0.0, 0.0, 0.0],
        moment: 0.0,
    }];
    let paw_root = std::env::var("MANDACARU_PAW_PATH").unwrap_or_else(|_| {
        "/Users/leseixas/Dropbox/Repositories/seixas-research/mandacaru-paw-v3".into()
    });
    let paw_path = std::path::PathBuf::from(paw_root).join("pbe-sr/Al.parquet");
    let digest = dataset_content_sha256(&ctx, &paw_path).unwrap();
    let path_str = paw_path.to_string_lossy().into_owned();
    let al_ds = Arc::new(PawDataset::read(&ctx, &paw_path).unwrap());

    let input = SetupInput {
        lattice,
        grid_shape: [12, 12, 12],
        atoms,
        kpoints_frac: Vec::new(),
        weights: Vec::new(),
        mesh: Some(([4, 4, 4], true)),
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: "DZP".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(vec![(path_str, digest)]),
        hubbard_u: None,
        charge: None,
        recipes: None,
        projector_basis: "raw".into(),
    };
    let setup = Arc::new(create_setup(&ctx, input, vec![al_ds]).unwrap());
    let crystal = Arc::new(setup.build(&ctx).unwrap());
    let result = Arc::new(
        crystal
            .solve(&Options {
                tolerance: 1e-7,
                density_tolerance: 1e-5,
                smearing: Smearing::FermiDirac,
                width: 0.2 / 27.211386245988,
                ..Options::default()
            })
            .unwrap(),
    );
    assert!(result.converged, "fcc Al SCF did not converge");

    let mesh = MeshIndex::new([4, 4, 4], [0.0; 3]).unwrap();
    let sampler = Sampler::new(&crystal, &result, &setup).unwrap();
    let mut req = Request::new(vec![0.05, 0.20, 0.80], 0.02, Kernel::Adiabatic);
    req.drude_damping = Some(0.02);
    let eps = dielectric(&sampler, &mesh, &req).unwrap();

    let wp2_iso =
        (eps.plasma_frequency[0][0] + eps.plasma_frequency[1][1] + eps.plasma_frequency[2][2])
            / 3.0;
    let wp_ev = wp2_iso.sqrt() * 27.211386245988;
    println!(
        "fcc Al Drude omega_p={wp_ev:.2} eV | Re[eps(0.05 Ha)]={:.2}, Im[eps(0.05 Ha)]={:.2}",
        eps.tensor[0][0][0].re, eps.tensor[0][0][0].im
    );
    assert!(
        wp_ev > 5.0,
        "expected metallic Drude plasma frequency > 5 eV, got {wp_ev:.2}"
    );
    assert!(
        eps.tensor[0][0][0].re < 0.0,
        "Drude metal must have Re[eps(w)] < 0 below plasma frequency"
    );

    // Metallic RT-TD-DFT propagation with fractional occupations
    let mut rt_req = RealTimeRequest::new([1.0, 0.0, 0.0], 1e-3, 0.05, 8);
    rt_req.formulation = Formulation::Fixed;
    rt_req.reduce = false;
    let rt = prepare(&sampler, &rt_req)
        .unwrap()
        .propagate(&sampler, &rt_req)
        .unwrap();
    assert_eq!(rt.current.len(), 9);
    assert!(rt.current.iter().flatten().all(|v| v.is_finite()));
    println!(
        "fcc Al RT-TD-DFT: J_x(t=0)={:.3e}, J_x(t_end)={:.3e}",
        rt.current[0][0], rt.current[8][0]
    );
}

#[test]
fn si_finite_q_eels_plasmon_and_symmetry() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let a = 10.26; // 5.43 Angstrom bulk Si lattice constant in Bohr
    let lattice = Matrix3::new(
        0.0,
        0.5 * a,
        0.5 * a,
        0.5 * a,
        0.0,
        0.5 * a,
        0.5 * a,
        0.5 * a,
        0.0,
    );
    let atoms = vec![
        AtomSpec {
            species: 0,
            symbol: "Si".into(),
            fractional: [0.0, 0.0, 0.0],
            moment: 0.0,
        },
        AtomSpec {
            species: 0,
            symbol: "Si".into(),
            fractional: [0.25, 0.25, 0.25],
            moment: 0.0,
        },
    ];
    let paw_root = std::env::var("MANDACARU_PAW_PATH").unwrap_or_else(|_| {
        "/Users/leseixas/Dropbox/Repositories/seixas-research/mandacaru-paw-v3".into()
    });
    let paw_path = std::path::PathBuf::from(paw_root).join("pbe-sr/Si.parquet");
    let digest = dataset_content_sha256(&ctx, &paw_path).unwrap();
    let path_str = paw_path.to_string_lossy().into_owned();
    let si_ds = Arc::new(PawDataset::read(&ctx, &paw_path).unwrap());
    let input = SetupInput {
        lattice,
        grid_shape: [12, 12, 12],
        atoms,
        kpoints_frac: Vec::new(),
        weights: Vec::new(),
        mesh: Some(([3, 3, 3], false)),
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: "DZP".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(vec![(path_str.clone(), digest.clone()), (path_str, digest)]),
        hubbard_u: None,
        charge: None,
        recipes: None,
        projector_basis: "raw".into(),
    };
    let setup = Arc::new(create_setup(&ctx, input, vec![si_ds]).unwrap());
    let crystal = Arc::new(setup.build(&ctx).unwrap());
    let result = Arc::new(
        crystal
            .solve(&Options {
                tolerance: 1e-7,
                density_tolerance: 1e-5,
                ..Options::default()
            })
            .unwrap(),
    );
    assert!(result.converged, "bulk Si SCF did not converge");

    let mesh = MeshIndex::new([3, 3, 3], [0.0; 3]).unwrap();
    let sampler = Sampler::new(&crystal, &result, &setup).unwrap();
    let ha_to_ev = 27.211386245988;
    // Sweep 6 eV .. 26 eV in 0.5 eV steps around the bulk Si plasmon (~16.5 eV)
    let energies: Vec<f64> = (12..=52).map(|i| (i as f64 * 0.5) / ha_to_ev).collect();

    let mut req_sym =
        EelsRequest::new([1.0 / 3.0, 0.0, 0.0], energies.clone(), 0.5 / ha_to_ev, 3.0);
    req_sym.kernel = Kernel::Hartree;
    req_sym.local_fields = true;
    req_sym.use_symmetry = true;
    let eels_rpa_sym = eels_spectrum(&sampler, &mesh, &req_sym).unwrap();

    let mut req_nosym = req_sym.clone();
    req_nosym.use_symmetry = false;
    let eels_rpa_nosym = eels_spectrum(&sampler, &mesh, &req_nosym).unwrap();

    assert!(
        eels_rpa_sym.ibz_k_points < mesh.points(),
        "expected little-group reduction: ibz={} vs nk={}",
        eels_rpa_sym.ibz_k_points,
        mesh.points()
    );
    for (a, b) in eels_rpa_sym
        .loss_function
        .iter()
        .zip(&eels_rpa_nosym.loss_function)
    {
        assert!(
            (a - b).abs() < 1e-7,
            "symmetry vs full-mesh EELS loss mismatch: {a} vs {b}"
        );
    }

    let mut req_alda = req_sym.clone();
    req_alda.kernel = Kernel::Adiabatic;
    let eels_alda = eels_spectrum(&sampler, &mesh, &req_alda).unwrap();

    let wp_rpa_ev = eels_rpa_sym.plasmon_peak_energy * ha_to_ev;
    let wp_alda_ev = eels_alda.plasmon_peak_energy * ha_to_ev;
    println!(
        "Si EELS q=[1/3,0,0] (|q|={:.3} Bohr^-1, ng={}, ibz={}/{}): RPA wp={wp_rpa_ev:.2} eV (loss={:.3}), ALDA wp={wp_alda_ev:.2} eV (loss={:.3})",
        eels_rpa_sym.q_norm,
        eels_rpa_sym.g_vectors,
        eels_rpa_sym.ibz_k_points,
        mesh.points(),
        eels_rpa_sym.plasmon_peak_loss,
        eels_alda.plasmon_peak_loss
    );
    assert!(
        (13.0..=22.0).contains(&wp_rpa_ev),
        "expected Si RPA plasmon peak in 13-22 eV, got {wp_rpa_ev:.2} eV"
    );
    assert!(
        (13.0..=22.0).contains(&wp_alda_ev),
        "expected Si ALDA plasmon peak in 13-22 eV, got {wp_alda_ev:.2} eV"
    );
    assert!(eels_rpa_sym.plasmon_peak_loss > 0.5);
    assert!(eels_alda.plasmon_peak_loss > 0.5);
}
