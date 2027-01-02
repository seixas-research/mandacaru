use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{paw::Setup, ScfOptions};
use mandacaru_paw::{basis_recipe::Recipe, record::PawDataset};
use std::path::PathBuf;

fn paw_path(set: &str, symbol: &str) -> PathBuf {
    let base = std::env::var("MANDACARU_PAW_PATH").unwrap_or_else(|_| {
        "/home/leseixas/Dropbox/Repositories/seixas-research/mandacaru-paw-v4".to_string()
    });
    PathBuf::from(base)
        .join(set)
        .join(format!("{symbol}.parquet"))
}

fn dummy_grid() -> SpatialGrid {
    SpatialGrid::new(
        [4, 4, 4],
        [0.0; 3],
        [5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0],
        false,
    )
    .unwrap()
}

fn run_paw_nao(
    ctx: &Context,
    set: &str,
    functional: &str,
    symbols: &[&str],
    numbers: Vec<u8>,
    positions_ang: Vec<[f64; 3]>,
    particles: [usize; 2],
    unrestricted: bool,
    level: u8,
) -> f64 {
    let mut unique: Vec<&str> = Vec::new();
    let mut atoms = Vec::with_capacity(symbols.len());
    for &sym in symbols {
        if let Some(idx) = unique.iter().position(|&s| s == sym) {
            atoms.push(idx);
        } else {
            atoms.push(unique.len());
            unique.push(sym);
        }
    }
    let datasets: Vec<PawDataset> = unique
        .iter()
        .map(|&s| PawDataset::read(ctx, &paw_path(set, s)).expect("read v4 dataset"))
        .collect();
    let recipes: Vec<Recipe> = vec![Recipe::new(2, 1, None); unique.len()];
    let cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let geom = Geometry::new(
        numbers,
        positions_ang,
        cell,
        [false; 3],
        LengthUnit::Angstrom,
    )
    .expect("geometry");
    let setup = Setup::from_datasets(
        ctx,
        &geom,
        &datasets,
        atoms,
        &recipes,
        Some(functional),
        Some(level),
    )
    .expect("PAW-NAO setup");
    let ints = setup
        .at_geometry_atomic(ctx, geom, dummy_grid(), level, "spectral", 1e-8)
        .expect("PAW-NAO integrals");
    let opts = ScfOptions {
        max_iterations: 150,
        tolerance: 1e-8,
        diis: true,
        guesses: 3,
        symmetrize: false,
    };
    let st = ints
        .kohn_sham(functional, particles, unrestricted, &opts)
        .expect("PAW-NAO SCF");
    assert!(st.converged, "PAW-NAO SCF did not converge");
    st.electronic_energy + ints.nuclear
}

#[test]
fn paw_nao_atoms_translation_levels_and_functionals() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();

    // 1. H (spin-polarized) and He (closed-shell) atoms converge tightly across L0 -> L1 -> L2.
    let e_he_0 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["He"],
        vec![2],
        vec![[0.0; 3]],
        [1, 1],
        false,
        0,
    );
    let e_he_1 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["He"],
        vec![2],
        vec![[0.0; 3]],
        [1, 1],
        false,
        1,
    );
    let e_he_2 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["He"],
        vec![2],
        vec![[0.0; 3]],
        [1, 1],
        false,
        2,
    );
    assert!((e_he_1 - e_he_2).abs() < 1e-3, "He L1-L2 diff too large");
    assert!(
        (e_he_1 - e_he_2).abs() < (e_he_0 - e_he_2).abs(),
        "He L1 must be closer to L2 than L0"
    );

    let e_h_1 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["H"],
        vec![1],
        vec![[0.0; 3]],
        [1, 0],
        true,
        1,
    );
    let e_h_2 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["H"],
        vec![1],
        vec![[0.0; 3]],
        [1, 0],
        true,
        2,
    );
    assert!((e_h_1 - e_h_2).abs() < 1e-3, "H L1-L2 diff too large");

    // 2. Rigid translation invariance on H2O (< 1e-10 Ha even at level 0 — zero egg-box).
    let h2o = vec![[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]];
    let shift = [0.371, -0.529, 0.813];
    let h2o_shifted: Vec<[f64; 3]> = h2o
        .iter()
        .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
        .collect();
    let e0 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["O", "H", "H"],
        vec![8, 1, 1],
        h2o.clone(),
        [4, 4],
        false,
        0,
    );
    let e0_s = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["O", "H", "H"],
        vec![8, 1, 1],
        h2o_shifted,
        [4, 4],
        false,
        0,
    );
    assert!(
        (e0 - e0_s).abs() < 1e-10,
        "PAW-NAO must be translation invariant"
    );

    // 3. Molecular convergence on H2O and N2 (L1 within 1 mHa of L2).
    let e_h2o_1 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["O", "H", "H"],
        vec![8, 1, 1],
        h2o.clone(),
        [4, 4],
        false,
        1,
    );
    let e_h2o_2 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["O", "H", "H"],
        vec![8, 1, 1],
        h2o.clone(),
        [4, 4],
        false,
        2,
    );
    assert!((e_h2o_1 - e_h2o_2).abs() < 1e-3, "H2O L1-L2 diff too large");

    let n2 = vec![[0.0, 0.0, -0.55], [0.0, 0.0, 0.55]];
    let e_n2_0 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["N", "N"],
        vec![7, 7],
        n2.clone(),
        [5, 5],
        false,
        0,
    );
    let e_n2_1 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["N", "N"],
        vec![7, 7],
        n2.clone(),
        [5, 5],
        false,
        1,
    );
    let e_n2_2 = run_paw_nao(
        &ctx,
        "lda-sr",
        "lda",
        &["N", "N"],
        vec![7, 7],
        n2,
        [5, 5],
        false,
        2,
    );
    assert!(
        (e_n2_1 - e_n2_2).abs() < (e_n2_0 - e_n2_2).abs(),
        "N2 must converge L0 -> L1 -> L2"
    );

    // 4. PBE & r2SCAN on H2O (pbe-sr) and spin-polarized O2.
    let e_pbe = run_paw_nao(
        &ctx,
        "pbe-sr",
        "pbe",
        &["O", "H", "H"],
        vec![8, 1, 1],
        h2o.clone(),
        [4, 4],
        false,
        1,
    );
    let e_r2 = run_paw_nao(
        &ctx,
        "pbe-sr",
        "r2scan",
        &["O", "H", "H"],
        vec![8, 1, 1],
        h2o,
        [4, 4],
        false,
        1,
    );
    assert!(e_pbe.is_finite() && e_r2.is_finite() && e_pbe < -10.0 && e_r2 < -10.0);

    let o2 = vec![[0.0, 0.0, -0.605], [0.0, 0.0, 0.605]];
    let e_o2_t = run_paw_nao(
        &ctx,
        "pbe-sr",
        "pbe",
        &["O", "O"],
        vec![8, 8],
        o2.clone(),
        [7, 5],
        true,
        1,
    );
    let e_o2_s = run_paw_nao(
        &ctx,
        "pbe-sr",
        "pbe",
        &["O", "O"],
        vec![8, 8],
        o2,
        [6, 6],
        false,
        1,
    );
    assert!(
        e_o2_t < e_o2_s,
        "O2 triplet must lie below closed-shell singlet"
    );

    // 5. Float32 refusal (binding rule: PAW-NAO is float64 only).
    let ds_h = PawDataset::read(&ctx, &paw_path("lda-sr", "H")).unwrap();
    let cell = [[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]];
    let g_h = Geometry::new(
        vec![1],
        vec![[0.0; 3]],
        cell,
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let setup = Setup::from_datasets(
        &ctx,
        &g_h,
        &[ds_h],
        vec![0],
        &[Recipe::new(2, 1, None)],
        Some("lda"),
        Some(0),
    )
    .unwrap();
    let err = setup
        .at_geometry_float32(&ctx, g_h, dummy_grid(), "spectral", 1e-8)
        .err()
        .unwrap();
    assert!(
        err.to_string().contains("PAW-NAO"),
        "expected PAW-NAO float32 refusal, got: {err}"
    );
}

/// Analytic forces (Ha/Bohr, `3 * atoms` values) of a PAW-NAO molecule on the LDA dataset set.
fn paw_nao_forces(
    ctx: &Context,
    symbols: &[&str],
    numbers: Vec<u8>,
    positions_bohr: Vec<[f64; 3]>,
    particles: [usize; 2],
    level: u8,
) -> Vec<f64> {
    let mut unique: Vec<&str> = Vec::new();
    let mut atoms = Vec::with_capacity(symbols.len());
    for &sym in symbols {
        if let Some(idx) = unique.iter().position(|&s| s == sym) {
            atoms.push(idx);
        } else {
            atoms.push(unique.len());
            unique.push(sym);
        }
    }
    let datasets: Vec<PawDataset> = unique
        .iter()
        .map(|&s| PawDataset::read(ctx, &paw_path("lda-sr", s)).expect("read v4 dataset"))
        .collect();
    let recipes: Vec<Recipe> = vec![Recipe::new(2, 1, None); unique.len()];
    let cell = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let geom = Geometry::new(numbers, positions_bohr, cell, [false; 3], LengthUnit::Bohr)
        .expect("geometry");
    let setup = Setup::from_datasets(
        ctx,
        &geom,
        &datasets,
        atoms,
        &recipes,
        Some("lda"),
        Some(level),
    )
    .expect("PAW-NAO setup");
    let ints = setup
        .at_geometry_atomic(ctx, geom, dummy_grid(), level, "spectral", 1e-8)
        .expect("PAW-NAO integrals");
    let opts = ScfOptions {
        max_iterations: 150,
        tolerance: 1e-9,
        diis: true,
        guesses: 3,
        symmetrize: false,
    };
    let st = ints
        .kohn_sham("lda", particles, false, &opts)
        .expect("PAW-NAO SCF");
    assert!(st.converged, "PAW-NAO SCF did not converge");
    ints.gradient(&st)
        .expect("PAW-NAO gradient")
        .total
        .as_slice()
        .to_vec()
}

#[test]
fn paw_nao_forces_restore_a_bond_and_sum_to_zero() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    // The gradient of a stretched H2 (1.2 bohr beyond its minimum) pulls the atoms together
    // along the bond only: dE/dz is negative on the lower atom and positive on the upper one.
    let h2 = paw_nao_forces(
        &ctx,
        &["H", "H"],
        vec![1, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.6]],
        [1, 1],
        0,
    );
    assert!(h2[2] < -0.05 && h2[5] > 0.05, "bond not restored: {h2:?}");
    assert!((h2[2] + h2[5]).abs() < 1e-6, "net force on H2: {h2:?}");
    for k in [0, 1, 3, 4] {
        assert!(h2[k].abs() < 1e-6, "transverse force on H2: {h2:?}");
    }
    // A free, distorted H3+ has no net force: the grid moves with the atoms.
    let h3 = paw_nao_forces(
        &ctx,
        &["H", "H", "H"],
        vec![1, 1, 1],
        vec![[0.0, 0.0, 0.0], [0.12, 1.52, 0.18], [-0.08, -0.41, 1.99]],
        [1, 1],
        0,
    );
    for k in 0..3 {
        let net = h3[k] + h3[3 + k] + h3[6 + k];
        assert!(net.abs() < 1e-6, "net force component {k} on H3+: {net}");
    }
}

#[test]
fn paw_nao_pn3_hse06_and_pbe0() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let cell = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let opts = ScfOptions {
        max_iterations: 150,
        tolerance: 1e-9,
        diis: true,
        guesses: 3,
        symmetrize: false,
    };

    // PBE0 and HSE06 on stretched H2 restore the bond along z with zero net force.
    let ds_h = PawDataset::read(&ctx, &paw_path("pbe-sr", "H")).expect("read H pbe-sr");
    let g_h2 = Geometry::new(
        vec![1, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]],
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    for xc in ["pbe0", "hse06"] {
        let setup = Setup::from_datasets(
            &ctx,
            &g_h2,
            std::slice::from_ref(&ds_h),
            vec![0, 0],
            &[Recipe::new(1, 0, None)],
            Some(xc),
            Some(0),
        )
        .expect("setup");
        let ints = setup
            .at_geometry_atomic(&ctx, g_h2.clone(), dummy_grid(), 0, "spectral", 1e-8)
            .expect("ints");
        let st = ints.kohn_sham(xc, [1, 1], false, &opts).expect("scf");
        assert!(st.converged, "{xc} SCF did not converge");
        let grad = ints.gradient(&st).expect("grad");
        let g = grad.total.as_slice();
        assert!(g[2] < -0.02 && g[5] > 0.02, "{xc} bond not restored: {g:?}");
        assert!((g[2] + g[5]).abs() < 1e-6, "{xc} net force: {g:?}");
    }
}

#[test]
fn paw_nao_pn3_hubbard() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let cell = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let opts = ScfOptions {
        max_iterations: 150,
        tolerance: 1e-9,
        diis: true,
        guesses: 3,
        symmetrize: false,
    };

    // Collinear DFT+U on O2 triplet raises total energy and keeps zero net force.
    let ds_o = PawDataset::read(&ctx, &paw_path("pbe-sr", "O")).expect("read O pbe-sr");
    let g_o2 = Geometry::new(
        vec![8, 8],
        vec![[0.0, 0.0, -1.15], [0.0, 0.0, 1.15]],
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let run_o2 = |hub: Option<&str>| {
        let req = hub.map(|j| mandacaru_models::hubbard_request::Request::parse(j).unwrap());
        let setup = Setup::from_datasets_with_hubbard(
            &ctx,
            &g_o2,
            std::slice::from_ref(&ds_o),
            vec![0, 0],
            &[Recipe::new(1, 0, None)],
            Some("pbe"),
            Some(0),
            req,
        )
        .expect("o2 setup");
        let ints = setup
            .at_geometry_atomic(&ctx, g_o2.clone(), dummy_grid(), 0, "spectral", 1e-8)
            .expect("o2 ints");
        let st = ints.kohn_sham("pbe", [7, 5], true, &opts).expect("o2 scf");
        assert!(st.converged);
        let grad = ints.gradient(&st).expect("o2 grad");
        (
            st.electronic_energy + ints.nuclear,
            grad.total.as_slice().to_vec(),
        )
    };
    let (e_plain, _) = run_o2(None);
    let (e_u, g_u) = run_o2(Some(r#"{"O": {"l": "p", "U": 4.0}}"#));
    assert!(
        e_u > e_plain + 1e-3,
        "DFT+U should raise energy: {e_u} vs {e_plain}"
    );
    for k in 0..3 {
        assert!(
            (g_u[k] + g_u[3 + k]).abs() < 1e-6,
            "O2+U net force: {g_u:?}"
        );
    }
}

#[test]
fn paw_nao_pn3_spinor_noncollinear() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let cell = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let opts = ScfOptions {
        max_iterations: 200,
        tolerance: 1e-9,
        diis: true,
        guesses: 3,
        symmetrize: false,
    };

    // Tilted noncollinear O2 matches collinear triplet O2 energy and has zero net force.
    let ds_o = PawDataset::read(&ctx, &paw_path("pbe-sr", "O")).expect("read O pbe-sr");
    let g_o2 = Geometry::new(
        vec![8, 8],
        vec![[0.0, 0.0, -1.15], [0.0, 0.0, 1.15]],
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let setup_o2 = Setup::from_datasets(
        &ctx,
        &g_o2,
        &[ds_o],
        vec![0, 0],
        &[Recipe::new(1, 0, None)],
        Some("pbe"),
        Some(0),
    )
    .unwrap();
    let ints_o2 = setup_o2
        .at_geometry_atomic(&ctx, g_o2, dummy_grid(), 0, "spectral", 1e-8)
        .unwrap();
    let st_col = ints_o2.kohn_sham("pbe", [7, 5], true, &opts).unwrap();
    let st_nc = ints_o2
        .spinor_kohn_sham_noncollinear(
            "pbe",
            0,
            &[[0.6, 0.0, 0.8], [0.6, 0.0, 0.8]],
            Some(12),
            &opts,
        )
        .unwrap();
    assert!(st_col.converged && st_nc.converged);
    assert!(
        (st_col.electronic_energy - st_nc.electronic_energy).abs() < 1e-6,
        "noncollinear O2 ({}) must match collinear ({})",
        st_nc.electronic_energy,
        st_col.electronic_energy
    );
    let g_nc = ints_o2.gradient(&st_nc).unwrap();
    let g = g_nc.total.as_slice();
    for k in 0..3 {
        assert!(
            (g[k] + g[3 + k]).abs() < 1e-6,
            "noncollinear net force: {g:?}"
        );
    }
}

#[test]
fn paw_nao_pn3_spin_orbit() {
    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let cell = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let opts = ScfOptions {
        max_iterations: 200,
        tolerance: 1e-9,
        diis: true,
        guesses: 3,
        symmetrize: false,
    };

    // Dirac spin-orbit HBr (pbe-fr): stretched bond restored and net force zero.
    let ds_h = PawDataset::read(&ctx, &paw_path("pbe-fr", "H")).expect("read H pbe-fr");
    let ds_br = PawDataset::read(&ctx, &paw_path("pbe-fr", "Br")).expect("read Br pbe-fr");
    let g_hbr = Geometry::new(
        vec![1, 35],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 3.2]],
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let setup_hbr = Setup::from_datasets(
        &ctx,
        &g_hbr,
        &[ds_h, ds_br],
        vec![0, 1],
        &[Recipe::new(1, 0, None), Recipe::new(1, 0, None)],
        Some("pbe"),
        Some(0),
    )
    .unwrap();
    assert!(
        setup_hbr.has_spin_orbit(),
        "pbe-fr Br must carry spin-orbit"
    );
    let ints_hbr = setup_hbr
        .at_geometry_atomic(&ctx, g_hbr, dummy_grid(), 0, "spectral", 1e-8)
        .unwrap();
    let st_hbr = ints_hbr.spinor_kohn_sham("pbe", 8, &opts).unwrap();
    assert!(st_hbr.converged);
    let g_hbr_an = ints_hbr.gradient(&st_hbr).unwrap();
    let gb = g_hbr_an.total.as_slice();
    assert!(
        gb[2] < -0.02 && gb[5] > 0.02,
        "HBr SOC bond not restored: {gb:?}"
    );
    for k in 0..3 {
        assert!(
            (gb[k] + gb[3 + k]).abs() < 1e-6,
            "HBr SOC net force: {gb:?}"
        );
    }
}

#[test]
fn paw_nao_pn5_hf_and_quantum_methods() {
    use mandacaru_quantum::{response, ModelProblem, SolveOptions};
    use num_complex::Complex;

    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let opts = ScfOptions {
        max_iterations: 200,
        tolerance: 1e-10,
        diis: true,
        guesses: 3,
        symmetrize: false,
    };

    let exact_ground = |prob: &mandacaru_quantum::QuantumProblem| -> f64 {
        let basis = prob.register("exact").unwrap();
        let dim = basis.len();
        let mut h = nalgebra::DMatrix::<Complex<f64>>::zeros(dim, dim);
        let mut ej = vec![Complex::new(0.0, 0.0); dim];
        for j in 0..dim {
            ej[j] = Complex::new(1.0, 0.0);
            let col = prob.hamiltonian.apply(&ctx, basis, &ej).unwrap();
            for i in 0..dim {
                h[(i, j)] = col.as_slice()[i];
            }
            ej[j] = Complex::new(0.0, 0.0);
        }
        mandacaru_math::linalg::eigen(h).unwrap().0[0]
    };

    // 1. Stretched H2 (pbe-sr, SZ): RHF, VQE, and ADAPT-VQE restore bond with zero net force
    //    and VQE/ADAPT-VQE match exact diagonalization of the same second-quantized model.
    let ds_h = PawDataset::read(&ctx, &paw_path("pbe-sr", "H")).expect("read H pbe-sr");
    let g_h2 = Geometry::new(
        vec![1, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.2]],
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let setup_h2 = Setup::from_datasets(
        &ctx,
        &g_h2,
        &[ds_h],
        vec![0, 0],
        &[Recipe::new(1, 0, None)],
        None,
        Some(0),
    )
    .unwrap();
    let ints_h2 = setup_h2
        .at_geometry_atomic(&ctx, g_h2, dummy_grid(), 0, "spectral", 1e-10)
        .unwrap();
    let rhf = ints_h2.mean_field("rhf", [1, 1], &opts).unwrap();
    let e_rhf = rhf.electronic_energy + ints_h2.nuclear;
    let g_rhf = ints_h2.gradient(&rhf).unwrap();
    let gr = g_rhf.total.as_slice();
    assert!(
        gr[2] < -0.02 && gr[5] > 0.02,
        "H2 RHF not restoring: {gr:?}"
    );
    for k in 0..3 {
        assert!((gr[k] + gr[3 + k]).abs() < 1e-8, "H2 RHF net force: {gr:?}");
    }

    let model = rhf.model(&ints_h2).unwrap();
    let prob = model
        .problem(&ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let e_ed = exact_ground(&prob);
    for adapt in [false, true] {
        let solved = prob
            .solve(
                &SolveOptions {
                    adapt,
                    energy_tolerance: Some(1e-10),
                    gradient_tolerance: Some(1e-8),
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        assert!(
            (solved.energy - e_ed).abs() < 1e-7,
            "adapt={adapt} energy {} vs ED {e_ed}",
            solved.energy
        );
        assert!(solved.energy < e_rhf - 1e-3);
        let grad = response::gradient(
            &ints_h2,
            &rhf,
            &model,
            &prob,
            solved.state.as_slice(),
            &Default::default(),
        )
        .unwrap();
        let gq = grad.gradient.as_slice();
        assert!(gq[2] < -0.01 && gq[5] > 0.01, "H2 quantum grad: {gq:?}");
        for k in 0..3 {
            assert!(
                (gq[k] + gq[3 + k]).abs() < 1e-8,
                "H2 quantum net force: {gq:?}"
            );
        }
    }

    // 2. Open-shell UHF on stretched H2+ restores bond with zero net force.
    let uhf = ints_h2.mean_field("uhf", [1, 0], &opts).unwrap();
    let g_uhf = ints_h2.gradient(&uhf).unwrap();
    let gu = g_uhf.total.as_slice();
    for k in 0..3 {
        assert!(
            (gu[k] + gu[3 + k]).abs() < 1e-8,
            "H2+ UHF net force: {gu:?}"
        );
    }

    // 3. Frozen-core active-space ADAPT-VQE on stretched LiH matches ED with zero net force.
    let ds_li = PawDataset::read(&ctx, &paw_path("pbe-sr", "Li")).expect("read Li pbe-sr");
    let ds_h2 = PawDataset::read(&ctx, &paw_path("pbe-sr", "H")).expect("read H pbe-sr");
    let g_lih = Geometry::new(
        vec![3, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 4.8]],
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let setup_lih = Setup::from_datasets(
        &ctx,
        &g_lih,
        &[ds_li, ds_h2],
        vec![0, 1],
        &[Recipe::new(2, 0, None), Recipe::new(2, 0, None)],
        None,
        Some(0),
    )
    .unwrap();
    let ints_lih = setup_lih
        .at_geometry_atomic(&ctx, g_lih, dummy_grid(), 0, "spectral", 1e-10)
        .unwrap();
    let mf_lih = ints_lih.mean_field("rhf", [2, 2], &opts).unwrap();
    let model_lih = mf_lih
        .active_model(&ints_lih, r#"{"method":"energy","orbitals":2,"frozen":1}"#)
        .unwrap();
    let prob_lih = model_lih
        .problem(&ctx, "parity_reduced", true, false, true)
        .unwrap();
    let e_ed_lih = exact_ground(&prob_lih);
    let solved_lih = prob_lih
        .solve(
            &SolveOptions {
                adapt: true,
                energy_tolerance: Some(1e-10),
                gradient_tolerance: Some(1e-8),
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert!((solved_lih.energy - e_ed_lih).abs() < 1e-7);
    let grad_lih = response::gradient(
        &ints_lih,
        &mf_lih,
        &model_lih,
        &prob_lih,
        solved_lih.state.as_slice(),
        &Default::default(),
    )
    .unwrap();
    let gl = grad_lih.gradient.as_slice();
    assert!(gl[2] < -0.001 && gl[5] > 0.001, "LiH active force: {gl:?}");
    for k in 0..3 {
        assert!(
            (gl[k] + gl[3 + k]).abs() < 1e-7,
            "LiH active net force: {gl:?}"
        );
    }

    // 4. Spinor GHF on stretched HBr (pbe-fr) restores bond with zero net force.
    let ds_br = PawDataset::read(&ctx, &paw_path("pbe-fr", "Br")).expect("read Br pbe-fr");
    let ds_h_fr = PawDataset::read(&ctx, &paw_path("pbe-fr", "H")).expect("read H pbe-fr");
    let g_hbr = Geometry::new(
        vec![35, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 3.2]],
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let setup_hbr = Setup::from_datasets(
        &ctx,
        &g_hbr,
        &[ds_br, ds_h_fr],
        vec![0, 1],
        &[Recipe::new(1, 0, None), Recipe::new(1, 0, None)],
        None,
        Some(0),
    )
    .unwrap();
    let ints_hbr = setup_hbr
        .at_geometry_atomic(&ctx, g_hbr, dummy_grid(), 0, "spectral", 1e-10)
        .unwrap();
    let ghf = ints_hbr.mean_field("ghf", [4, 4], &opts).unwrap();
    let g_ghf = ints_hbr.gradient(&ghf).unwrap();
    let gb = g_ghf.total.as_slice();
    assert!(gb[2] < -0.01 && gb[5] > 0.01, "HBr GHF force: {gb:?}");
    for k in 0..3 {
        assert!(
            (gb[k] + gb[3 + k]).abs() < 1e-7,
            "HBr GHF net force: {gb:?}"
        );
    }
}

#[test]
fn paw_nao_pn5_excitations_realtime_embedding_and_refusals() {
    use mandacaru_models::realtime::{Gauge, Kernel as RtKernel, Kick, Request as RtRequest};
    use mandacaru_molecular::embedding::{ActiveOptions, EmbeddingOptions};
    use mandacaru_molecular::excitations::{
        excitations as solve_excitations, gradient::excited_state as solve_excited_state,
        Approximation, Request as ExcRequest, Spin as ExcSpin,
    };
    use mandacaru_periodic::solvation::SolventModel;

    let ctx = Context::new(Some(4), 4 << 30).unwrap();
    let cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let opts = ScfOptions {
        max_iterations: 150,
        tolerance: 1e-9,
        diis: true,
        guesses: 3,
        symmetrize: false,
    };

    // 1. H2O (pbe & r2scan, SZ): LR-TDDFT Casida, dipoles, RT-TDDFT, and explicit refusals.
    let ds_o = PawDataset::read(&ctx, &paw_path("pbe-sr", "O")).expect("read O pbe-sr");
    let ds_h = PawDataset::read(&ctx, &paw_path("pbe-sr", "H")).expect("read H pbe-sr");
    let g_h2o = Geometry::new(
        vec![8, 1, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let setup_pbe = Setup::from_datasets(
        &ctx,
        &g_h2o,
        &[ds_o, ds_h],
        vec![0, 1, 1],
        &[Recipe::new(1, 0, None), Recipe::new(1, 0, None)],
        Some("pbe"),
        Some(0),
    )
    .unwrap();
    let ints_pbe = setup_pbe
        .at_geometry_atomic(&ctx, g_h2o.clone(), dummy_grid(), 0, "spectral", 1e-9)
        .unwrap();
    let st_pbe = ints_pbe.kohn_sham("pbe", [4, 4], false, &opts).unwrap();
    let dip =
        mandacaru_molecular::multipoles::dipole_moment(&ints_pbe, &st_pbe.densities, [0.0; 3])
            .unwrap();
    assert!(dip[2].abs() > 0.3 && dip[0].abs() < 1e-6 && dip[1].abs() < 1e-6);

    let mut req = ExcRequest::new(2);
    req.approximation = Approximation::Casida;
    req.spin = Some(ExcSpin::Singlet);
    let exc_pbe = solve_excitations(&ints_pbe, &st_pbe, &req).unwrap();
    assert!(exc_pbe.energies[0] > 0.1 && exc_pbe.oscillator_strengths[0] >= 0.0);

    // Real-time TD-DFT (adiabatic and hartree with frozen PAW spheres).
    for kernel in [RtKernel::Adiabatic, RtKernel::Hartree] {
        let mut rt_req = RtRequest::new([0.0, 0.0, 1.0], 1e-4, 0.05, 8);
        rt_req.gauge = Gauge::Length;
        rt_req.kick = Kick::Density;
        rt_req.kernel = kernel;
        let rt = mandacaru_molecular::realtime::propagate(&ints_pbe, &st_pbe, &rt_req).unwrap();
        assert!(
            rt.energy_drift < 1e-2,
            "{kernel:?} drift {}",
            rt.energy_drift
        );
        let max_norm = rt.norm_error.iter().copied().fold(0.0_f64, f64::max);
        assert!(max_norm < 1e-10, "{kernel:?} norm {max_norm}");
    }

    // Explicit refusals by name: implicit solvent & excited-state forces.
    let solv_err = ints_pbe
        .converted::<f64>()
        .unwrap()
        .with_solvent(SolventModel::preset("water").unwrap())
        .err()
        .expect("PAW-NAO solvent must fail");
    assert!(solv_err.to_string().contains("PAW-NAO"), "{solv_err}");
    let exc_err = solve_excited_state(&ints_pbe, &st_pbe, &req, 0)
        .err()
        .expect("PAW-NAO excited-state force must fail");
    assert!(exc_err.to_string().contains("PAW-NAO"), "{exc_err}");

    // 2. PBET embedding on H2@He: DFT-in-DFT reproduces full KS energy to machine precision.
    let ds_h_emb = PawDataset::read(&ctx, &paw_path("pbe-sr", "H")).expect("read H");
    let ds_he = PawDataset::read(&ctx, &paw_path("pbe-sr", "He")).expect("read He");
    let g_emb = Geometry::new(
        vec![1, 1, 2],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 0.0, 6.0]],
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let setup_emb = Setup::from_datasets(
        &ctx,
        &g_emb,
        &[ds_h_emb, ds_he],
        vec![0, 0, 1],
        &[Recipe::new(1, 0, None), Recipe::new(1, 0, None)],
        Some("pbe"),
        Some(0),
    )
    .unwrap();
    let ints_emb = setup_emb
        .at_geometry_atomic(&ctx, g_emb, dummy_grid(), 0, "spectral", 1e-9)
        .unwrap();
    let st_emb = ints_emb.kohn_sham("pbe", [2, 2], false, &opts).unwrap();
    let e_ks = st_emb.electronic_energy + ints_emb.nuclear;
    let emb = ints_emb
        .embed(&st_emb, &EmbeddingOptions::atoms(vec![0, 1]))
        .unwrap();
    let sub = emb.solve_embedded(&ints_emb, &opts).unwrap();
    assert!((emb.dft_in_dft_energy(&ints_emb, &sub) - e_ks).abs() < 1e-10);
    let ham = emb
        .hamiltonian(
            &ints_emb,
            &sub,
            &ActiveOptions {
                frozen: 0,
                active_orbitals: Some(2),
                buffer: None,
            },
        )
        .unwrap();
    assert!(ham.report.reference_energy.is_finite());
}
