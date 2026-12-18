//! Electronic structure post-processing verification:
//! 1. Fatbands (orbital/real-harmonic Löwdin weights + SOC spin texture).
//! 2. Band unfolding for diagonal (2x1x1) and non-diagonal (conventional cubic FCC) Si supercells.
//! 3. Perturbed supercell unfolded spectral function A(k, E), projected fat-unfolding, and
//!    coarse-grid spectral interpolation.

use mandacaru_math::{units::from_user, units::Quantity, Context};
use mandacaru_paw::{digest::dataset_content_sha256, record::PawDataset};
use mandacaru_periodic::{
    analysis::{bands_at, partial_charges},
    bloch_mesh::Sampler,
    electric_field::ElectricFieldSpec,
    fatbands::fatbands_at,
    setup::parse::{create_setup, AtomSpec, SetupInput},
    solver::Options,
    unfolding::{
        infer_supercell_matrix, interpolate_spectral_function, spectral_function, unfold_bands,
        BroadeningKind,
    },
};
use nalgebra::Matrix3;
use std::sync::Arc;

fn si_primitive_lattice(a: f64) -> Matrix3<f64> {
    Matrix3::new(
        0.0,
        0.5 * a,
        0.5 * a,
        0.5 * a,
        0.0,
        0.5 * a,
        0.5 * a,
        0.5 * a,
        0.0,
    )
}

fn load_si_dataset(ctx: &Context, lib: &str) -> (String, String, Arc<PawDataset>) {
    let paw_root = std::env::var("MANDACARU_PAW_PATH").unwrap_or_else(|_| {
        "/Users/leseixas/Dropbox/Repositories/seixas-research/mandacaru-paw-v3".into()
    });
    let paw_path = std::path::PathBuf::from(paw_root).join(format!("{lib}/Si.parquet"));
    let digest = dataset_content_sha256(ctx, &paw_path).unwrap();
    let path_str = paw_path.to_string_lossy().into_owned();
    let ds = Arc::new(PawDataset::read(ctx, &paw_path).unwrap());
    (path_str, digest, ds)
}

fn solve_si(
    ctx: &Context,
    lattice: Matrix3<f64>,
    grid_shape: [usize; 3],
    fracs: &[[f64; 3]],
    mesh: [usize; 3],
    lib: &str,
    spinor: bool,
) -> (
    Arc<mandacaru_periodic::setup::PeriodicSetup>,
    Arc<mandacaru_periodic::Crystal>,
    Arc<mandacaru_periodic::PeriodicResult>,
) {
    let (path_str, digest, ds) = load_si_dataset(ctx, lib);
    let atoms: Vec<AtomSpec> = fracs
        .iter()
        .map(|&fractional| AtomSpec {
            species: 0,
            symbol: "Si".into(),
            fractional,
            moment: 0.0,
        })
        .collect();
    let dataset_files = vec![(path_str, digest); fracs.len()];
    let input = SetupInput {
        lattice,
        grid_shape,
        atoms,
        kpoints_frac: Vec::new(),
        weights: Vec::new(),
        mesh: Some((mesh, true)),
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(dataset_files),
        hubbard_u: None,
        charge: None,
        recipes: None,
        projector_basis: "raw".into(),
    };
    let setup = Arc::new(create_setup(ctx, input, vec![ds]).unwrap());
    let crystal = Arc::new(setup.build(ctx).unwrap());
    let result = Arc::new(
        crystal
            .solve(&Options {
                tolerance: 1e-7,
                density_tolerance: 1e-5,
                ..Options::default()
            })
            .unwrap(),
    );
    assert!(result.converged, "Si SCF did not converge");
    (setup, crystal, result)
}

#[test]
fn fatbands_si_weights_sum_and_soc_spin_texture() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let a = 10.26;
    let prim = si_primitive_lattice(a);
    let fracs = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]];
    let kpath = [
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.25],
        [0.5, 0.0, 0.5],
        [0.375, 0.375, 0.75],
    ];

    // 1. Unpolarized Si fatbands: verify sum rule == 1 and VBM p-character > 0.8
    let (setup, crystal, result) =
        solve_si(&ctx, prim, [10, 10, 10], &fracs, [2, 2, 2], "pbe-sr", false);
    let fb = fatbands_at(&crystal, &setup, &result, &kpath).unwrap();
    let n_orb = fb.orbitals.len();
    for k in 0..fb.n_k {
        for b in 0..fb.n_bands {
            let base = (k * fb.n_bands + b) * n_orb;
            let sum_w: f64 = fb.weights[base..base + n_orb].iter().sum();
            assert!(
                (sum_w - 1.0).abs() < 1e-10,
                "fatband weight sum at k={k}, band={b} is {sum_w}"
            );
        }
    }
    // VBM at Gamma (k=0, band=3) in Si is predominantly 3p
    let vbm_base = 3 * n_orb;
    let p_weight: f64 = fb
        .orbitals
        .iter()
        .enumerate()
        .filter(|(_, o)| o.l == 1)
        .map(|(i, _)| fb.weights[vbm_base + i])
        .sum();
    println!("Si VBM (Gamma) p-character = {p_weight:.4}");
    assert!(
        p_weight > 0.8,
        "expected VBM p-weight > 0.8, got {p_weight}"
    );

    // 2. Spinor (SOC) Si fatbands: verify weight sum == 1 and |<sigma>| <= 1
    let (setup_so, crystal_so, result_so) =
        solve_si(&ctx, prim, [10, 10, 10], &fracs, [2, 2, 2], "pbe-fr", true);
    let fb_so = fatbands_at(&crystal_so, &setup_so, &result_so, &kpath).unwrap();
    assert!(fb_so.spinor);
    assert_eq!(fb_so.spin_texture.len(), fb_so.n_k * fb_so.n_bands * 3);
    for k in 0..fb_so.n_k {
        for b in 0..fb_so.n_bands {
            let base = (k * fb_so.n_bands + b) * fb_so.orbitals.len();
            let sum_w: f64 = fb_so.weights[base..base + fb_so.orbitals.len()]
                .iter()
                .sum();
            assert!((sum_w - 1.0).abs() < 1e-10);
            let sbase = (k * fb_so.n_bands + b) * 3;
            let s_norm = (fb_so.spin_texture[sbase].powi(2)
                + fb_so.spin_texture[sbase + 1].powi(2)
                + fb_so.spin_texture[sbase + 2].powi(2))
            .sqrt();
            assert!(s_norm <= 1.0 + 1e-9, "spin texture norm {s_norm} > 1");
        }
    }
}

/// The primitive Si cell and its bands along the path the unfolding tests compare against.
struct SiReference {
    ctx: Context,
    a: f64,
    prim: Matrix3<f64>,
    kpath_pc: [[f64; 3]; 4],
    ref_bands: mandacaru_periodic::analysis::OffMeshBands,
    nb_pc: usize,
}

fn si_unfolding_reference() -> SiReference {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let a = 10.26;
    let prim = si_primitive_lattice(a);
    let prim_fracs = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]];
    let kpath_pc = [
        [0.0, 0.0, 0.0],
        [0.125, 0.0, 0.125],
        [0.25, 0.0, 0.25],
        [0.5, 0.0, 0.5],
    ];
    let (setup_pc, crystal_pc, res_pc) = solve_si(
        &ctx,
        prim,
        [10, 10, 10],
        &prim_fracs,
        [2, 2, 2],
        "pbe-sr",
        false,
    );
    let ref_bands = bands_at(&crystal_pc, &setup_pc, &res_pc, &kpath_pc).unwrap();
    let nb_pc = crystal_pc.bands();
    SiReference {
        ctx,
        a,
        prim,
        kpath_pc,
        ref_bands,
        nb_pc,
    }
}

/// A diagonal 2x1x1 supercell (multiplicity 2) unfolds onto the primitive bands: every state has
/// weight 0 or 1 and the active levels are the primitive levels. Split from the non-diagonal case
/// (one test of 30 s before 2026-12-17) so that each fits its limit.
#[test]
fn band_unfolding_diagonal_supercell_exact_identity() {
    let SiReference {
        ctx,
        prim,
        kpath_pc,
        ref_bands,
        nb_pc,
        ..
    } = si_unfolding_reference();

    // 1. Diagonal 2x1x1 supercell (multiplicity = 2)
    let sc_diag = Matrix3::from_columns(&[
        prim.column(0) * 2.0,
        prim.column(1).into_owned(),
        prim.column(2).into_owned(),
    ]);
    let m_diag = infer_supercell_matrix(&prim, &sc_diag, 1e-6).unwrap();
    assert_eq!(m_diag, [[2, 0, 0], [0, 1, 0], [0, 0, 1]]);
    let diag_fracs = [
        [0.0, 0.0, 0.0],
        [0.125, 0.25, 0.25],
        [0.5, 0.0, 0.0],
        [0.625, 0.25, 0.25],
    ];
    let (setup_d, crystal_d, res_d) = solve_si(
        &ctx,
        sc_diag,
        [20, 10, 10],
        &diag_fracs,
        [1, 2, 2],
        "pbe-sr",
        false,
    );
    let sampler_d = Sampler::new(&crystal_d, &res_d, &setup_d).unwrap();
    let unf_diag = unfold_bands(&sampler_d, &kpath_pc, &m_diag).unwrap();
    assert_eq!(unf_diag.multiplicity, 2);

    let mut max_w_err_diag = 0.0f64;
    let mut max_e_err_diag = 0.0f64;
    for k in 0..kpath_pc.len() {
        let mut active_e = Vec::new();
        for b in 0..unf_diag.n_bands {
            let idx = k * unf_diag.n_bands + b;
            let w = unf_diag.weights[idx];
            max_w_err_diag = max_w_err_diag.max(w.min((1.0 - w).abs()));
            if w > 0.5 {
                active_e.push(unf_diag.eigenvalues[idx]);
            }
        }
        assert_eq!(active_e.len(), nb_pc);
        for b in 0..nb_pc {
            max_e_err_diag =
                max_e_err_diag.max((active_e[b] - ref_bands.eigenvalues[k * nb_pc + b]).abs());
        }
    }
    println!(
        "Diagonal 2x1x1 Si unfolding: max_weight_dev={max_w_err_diag:.2e}, max_band_err={max_e_err_diag:.2e} Ha"
    );
    assert!(max_w_err_diag < 1e-6);
    assert!(max_e_err_diag < 2e-4);
}

/// The conventional cubic 8-atom Si cell (a non-diagonal supercell, multiplicity 4) unfolds onto the
/// primitive bands: the weights of each degenerate group sum to an integer and the active levels
/// are the primitive levels.
#[test]
fn band_unfolding_nondiagonal_supercell_exact_identity() {
    let SiReference {
        ctx,
        a,
        prim,
        kpath_pc,
        ref_bands,
        nb_pc,
    } = si_unfolding_reference();

    let sc_conv = Matrix3::from_diagonal(&nalgebra::Vector3::new(a, a, a));
    let m_conv = infer_supercell_matrix(&prim, &sc_conv, 1e-6).unwrap();
    assert_eq!(m_conv, [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]);
    let conv_fracs = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ];
    let (setup_c, crystal_c, res_c) = solve_si(
        &ctx,
        sc_conv,
        [14, 14, 14],
        &conv_fracs,
        [1, 1, 1],
        "pbe-sr",
        false,
    );
    let sampler_c = Sampler::new(&crystal_c, &res_c, &setup_c).unwrap();
    let unf_conv = unfold_bands(&sampler_c, &kpath_pc, &m_conv).unwrap();
    assert_eq!(unf_conv.multiplicity, 4);

    let mut max_w_err_conv = 0.0f64;
    let mut max_e_err_conv = 0.0f64;
    for k in 0..kpath_pc.len() {
        let mut active_e = Vec::new();
        let mut b = 0;
        while b < unf_conv.n_bands {
            let e0 = unf_conv.eigenvalues[k * unf_conv.n_bands + b];
            let mut w_mult = 0.0;
            let mut b_end = b;
            while b_end < unf_conv.n_bands
                && (unf_conv.eigenvalues[k * unf_conv.n_bands + b_end] - e0).abs() < 1e-4
            {
                w_mult += unf_conv.weights[k * unf_conv.n_bands + b_end];
                b_end += 1;
            }
            let mult_count = w_mult.round() as usize;
            max_w_err_conv = max_w_err_conv.max((w_mult - w_mult.round()).abs());
            for _ in 0..mult_count {
                active_e.push(e0);
            }
            b = b_end;
        }
        assert_eq!(active_e.len(), nb_pc);
        for b in 0..nb_pc {
            max_e_err_conv =
                max_e_err_conv.max((active_e[b] - ref_bands.eigenvalues[k * nb_pc + b]).abs());
        }
    }
    println!(
        "Non-diagonal conv-FCC Si unfolding: max_weight_dev={max_w_err_conv:.2e}, max_band_err={max_e_err_conv:.2e} Ha"
    );
    assert!(max_w_err_conv < 1e-6);
    assert!(max_e_err_conv < 2e-3);
}

#[test]
fn perturbed_supercell_spectral_function_and_interpolation() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let a = 10.26;
    let prim = si_primitive_lattice(a);
    let sc_diag = Matrix3::from_columns(&[
        prim.column(0) * 2.0,
        prim.column(1).into_owned(),
        prim.column(2).into_owned(),
    ]);
    let m_diag = [[2, 0, 0], [0, 1, 0], [0, 0, 1]];
    // Displace atom 0 along x to break primitive translational symmetry (band splitting & fractional weights).
    let pert_fracs = [
        [0.03, 0.0, 0.0],
        [0.125, 0.25, 0.25],
        [0.5, 0.0, 0.0],
        [0.625, 0.25, 0.25],
    ];
    let (setup, crystal, res) = solve_si(
        &ctx,
        sc_diag,
        [20, 10, 10],
        &pert_fracs,
        [1, 2, 2],
        "pbe-sr",
        false,
    );
    let sampler = Sampler::new(&crystal, &res, &setup).unwrap();

    let dense_k: Vec<[f64; 3]> = (0..=8).map(|i| [i as f64 / 16.0, 0.0, 0.0]).collect();
    let coarse_k: Vec<[f64; 3]> = (0..=4).map(|i| [i as f64 / 8.0, 0.0, 0.0]).collect();

    let unf_dense = unfold_bands(&sampler, &dense_k, &m_diag).unwrap();
    let unf_coarse = unfold_bands(&sampler, &coarse_k, &m_diag).unwrap();

    // Verify fractional spectral weights (0 < P < 1) appear due to perturbation
    assert!(
        unf_dense.weights.iter().any(|&w| w > 0.02 && w < 0.98),
        "expected fractional unfolding weights in perturbed supercell"
    );

    let e_min = unf_dense
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        - 0.2;
    let e_max = unf_dense
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        + 0.2;
    let ne = 241;
    let de = (e_max - e_min) / (ne - 1) as f64;
    let energies: Vec<f64> = (0..ne).map(|i| e_min + i as f64 * de).collect();

    let sf_dense =
        spectral_function(&unf_dense, &energies, 0.03, BroadeningKind::Gaussian, None).unwrap();
    let sf_coarse =
        spectral_function(&unf_coarse, &energies, 0.03, BroadeningKind::Gaussian, None).unwrap();

    // Sum-rule check: integral of A(k, E) dE matches sum_m P_{Km}(k)
    let integ_0: f64 = sf_dense.values[0..ne].iter().sum::<f64>() * de;
    assert!(
        (integ_0 - sf_dense.sum_rule[0]).abs() < 5e-2,
        "spectral integral {integ_0:.4} vs sum_rule {:.4}",
        sf_dense.sum_rule[0]
    );

    // Coarse-to-dense spectral interpolation check
    let sf_interp =
        interpolate_spectral_function(&coarse_k, &sf_coarse, 1, &dense_k, 0.12).unwrap();
    let integ_interp: f64 = sf_interp.values[0..ne].iter().sum::<f64>() * de;
    assert!((integ_interp - sf_interp.sum_rule[0]).abs() < 5e-2);
    println!(
        "Perturbed Si A(k,E): sum_rule[0]={:.4}, integral={integ_0:.4}, interp_integral={integ_interp:.4}",
        sf_dense.sum_rule[0]
    );
}

#[test]
fn partial_charges_all_four_methods_nacl_crystal() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let paw_root = std::env::var("MANDACARU_PAW_PATH").unwrap_or_else(|_| {
        "/Users/leseixas/Dropbox/Repositories/seixas-research/mandacaru-paw-v3".into()
    });
    let na_path = std::path::PathBuf::from(&paw_root).join("pbe-sr/Na.parquet");
    let cl_path = std::path::PathBuf::from(&paw_root).join("pbe-sr/Cl.parquet");
    let na_dig = dataset_content_sha256(&ctx, &na_path).unwrap();
    let cl_dig = dataset_content_sha256(&ctx, &cl_path).unwrap();
    let na_ds = Arc::new(PawDataset::read(&ctx, &na_path).unwrap());
    let cl_ds = Arc::new(PawDataset::read(&ctx, &cl_path).unwrap());

    // Primitive rock-salt NaCl (a = 5.64 A)
    let a = from_user(5.64, Quantity::Length, false);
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
            symbol: "Na".into(),
            fractional: [0.0, 0.0, 0.0],
            moment: 0.0,
        },
        AtomSpec {
            species: 1,
            symbol: "Cl".into(),
            fractional: [0.5, 0.5, 0.5],
            moment: 0.0,
        },
    ];
    let input = SetupInput {
        lattice,
        grid_shape: [16, 16, 16],
        atoms,
        kpoints_frac: Vec::new(),
        weights: Vec::new(),
        mesh: Some(([2, 2, 2], true)),
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(vec![
            (na_path.to_string_lossy().into_owned(), na_dig),
            (cl_path.to_string_lossy().into_owned(), cl_dig),
        ]),
        hubbard_u: None,
        charge: None,
        recipes: None,
        projector_basis: "raw".into(),
    };
    let valences = [na_ds.valence_charge, cl_ds.valence_charge];
    let setup = Arc::new(create_setup(&ctx, input, vec![na_ds, cl_ds]).unwrap());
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
    assert!(result.converged, "NaCl SCF did not converge");

    let numbers = [11u8, 17u8];
    let mut bader_na = 0.0;
    let mut hirsh_na = 0.0;
    for method in ["mulliken", "hirshfeld", "voronoi", "bader"] {
        let pc = partial_charges(
            &crystal,
            &result,
            method,
            &numbers,
            None,
            Some(&valences),
            false,
        )
        .unwrap();
        println!(
            "NaCl {method:9}: q(Na)={:+.4}, q(Cl)={:+.4}, net={:+.2e}",
            pc.charges[0], pc.charges[1], pc.net_charge
        );
        assert!(
            pc.net_charge.abs() < 1e-5,
            "{method} net_charge = {}",
            pc.net_charge
        );
        assert!(pc.charges[0] > 0.0, "{method}: Na should be positive");
        assert!(pc.charges[1] < 0.0, "{method}: Cl should be negative");
        if method == "bader" {
            bader_na = pc.charges[0];
        }
        if method == "hirshfeld" {
            hirsh_na = pc.charges[0];
        }
    }
    assert!(
        bader_na > hirsh_na,
        "expected Bader ionic charge ({bader_na:.3}) > Hirshfeld ({hirsh_na:.3})"
    );
}

/// A bilayer on a 6 x 6 x 1 mesh (it holds the Dirac point K) with no field and with 1 V/A: the gap
/// opens and the interlayer charge transfer grows. Three fields (0, 0.5 and 1 V/A) took 28 to 36 s
/// with the exact sphere terms; the field of 1 V/A is the hard one of the two that open the gap
/// (the exact terms switch on late for it, `SPHERE_START_RESIDUAL`), so it stays.
#[test]
fn bilayer_graphene_electric_field_opens_band_gap() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let paw_root = std::env::var("MANDACARU_PAW_PATH").unwrap_or_else(|_| {
        "/Users/leseixas/Dropbox/Repositories/seixas-research/mandacaru-paw-v3".into()
    });
    let c_path = std::path::PathBuf::from(&paw_root).join("pbe-sr/C.parquet");
    let c_dig = dataset_content_sha256(&ctx, &c_path).unwrap();
    let c_ds = Arc::new(PawDataset::read(&ctx, &c_path).unwrap());

    let a = from_user(2.46, Quantity::Length, false);
    let c_vac = from_user(14.0, Quantity::Length, false);
    let d_inter = from_user(3.35, Quantity::Length, false);
    let z_bot = 0.5 - 0.5 * (d_inter / c_vac);
    let z_top = 0.5 + 0.5 * (d_inter / c_vac);

    let lattice = Matrix3::new(
        a,
        0.5 * a,
        0.0,
        0.0,
        0.5 * 3.0_f64.sqrt() * a,
        0.0,
        0.0,
        0.0,
        c_vac,
    );
    let atoms = vec![
        AtomSpec {
            species: 0,
            symbol: "C".into(),
            fractional: [0.0, 0.0, z_bot],
            moment: 0.0,
        },
        AtomSpec {
            species: 0,
            symbol: "C".into(),
            fractional: [1.0 / 3.0, 1.0 / 3.0, z_bot],
            moment: 0.0,
        },
        AtomSpec {
            species: 0,
            symbol: "C".into(),
            fractional: [1.0 / 3.0, 1.0 / 3.0, z_top],
            moment: 0.0,
        },
        AtomSpec {
            species: 0,
            symbol: "C".into(),
            fractional: [2.0 / 3.0, 2.0 / 3.0, z_top],
            moment: 0.0,
        },
    ];
    let path_str = c_path.to_string_lossy().into_owned();
    let base_input = SetupInput {
        lattice,
        grid_shape: [8, 8, 36],
        atoms,
        kpoints_frac: Vec::new(),
        weights: Vec::new(),
        mesh: Some(([6, 6, 1], true)),
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(vec![(path_str, c_dig); 4]),
        hubbard_u: None,
        charge: None,
        recipes: None,
        projector_basis: "raw".into(),
    };

    // Sample a fine line around K = (1/3, -1/3, 0) (Dirac point of 60-deg hex lattice)
    // to capture the Mexican-hat minimum gap
    let k_line: Vec<[f64; 3]> = (-8..=8)
        .map(|i| {
            [
                1.0 / 3.0 + i as f64 * 0.004,
                -1.0 / 3.0 + i as f64 * 0.002,
                0.0,
            ]
        })
        .collect();
    let ha_to_ev = 27.211386245988;
    let v_per_ang_to_au = 1.0 / 51.422_067_476_325_89;

    let mut gaps_ev = Vec::new();
    let mut layer_transfers = Vec::new();

    for ez_v_ang in [0.0, 1.0] {
        let mut setup = create_setup(&ctx, base_input.clone(), vec![c_ds.clone()]).unwrap();
        if ez_v_ang > 0.0 {
            setup = setup.with_electric_field(Some(ElectricFieldSpec {
                field: [0.0, 0.0, ez_v_ang * v_per_ang_to_au],
                dipole_correction: true,
                sawtooth_center: Some([0.5, 0.5, 0.0]),
            }));
        }
        let setup = Arc::new(setup);
        let crystal = Arc::new(setup.build(&ctx).unwrap());
        let result = Arc::new(
            crystal
                .solve(&Options {
                    tolerance: 1e-7,
                    density_tolerance: 1e-5,
                    width: 0.02 / ha_to_ev,
                    ..Options::default()
                })
                .unwrap(),
        );
        assert!(
            result.converged,
            "Bilayer graphene SCF failed at Ez={ez_v_ang}"
        );

        let bands = bands_at(&crystal, &setup, &result, &k_line).unwrap();
        let nb = crystal.bands();
        // 4 C atoms x 4 valence electrons = 16 electrons -> bands 7 (VBM) and 8 (CBM)
        let min_gap_ev = (0..k_line.len())
            .map(|k| (bands.eigenvalues[k * nb + 8] - bands.eigenvalues[k * nb + 7]) * ha_to_ev)
            .fold(f64::INFINITY, f64::min);

        let pc = partial_charges(
            &crystal,
            &result,
            "hirshfeld",
            &[6, 6, 6, 6],
            None,
            None,
            false,
        )
        .unwrap();
        let q_bot = pc.charges[0] + pc.charges[1];
        let q_top = pc.charges[2] + pc.charges[3];
        let dq = (q_top - q_bot).abs();
        println!(
            "AB Bilayer Graphene Ez={ez_v_ang:.2} V/A: min_gap={min_gap_ev:.4} eV, |q_top - q_bot|={dq:.5} e"
        );
        gaps_ev.push(min_gap_ev);
        layer_transfers.push(dq);
    }

    assert!(
        gaps_ev[0] < 0.02,
        "zero-field gap should be ~0, got {}",
        gaps_ev[0]
    );
    assert!(
        gaps_ev[1] > gaps_ev[0] + 0.02,
        "Ez=1.0 V/A must open a band gap"
    );
    assert!(
        layer_transfers[1] > layer_transfers[0],
        "interlayer charge transfer must increase with Ez"
    );
}
