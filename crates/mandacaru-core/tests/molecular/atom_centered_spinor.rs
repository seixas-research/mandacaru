//! Spinor (noncollinear) Kohn-Sham and its spin-orbit term on the all-electron numerical-orbital
//! basis (`NAO-AE`): a collinear moment is the unrestricted energy, a rotated global spin axis
//! leaves the energy unchanged, the ZORA spin-orbit term splits a closed p shell with the sign
//! and the order of magnitude of the measured fine structure, and a nonrelativistic basis has none.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

/// One cm^-1 in Hartree (CODATA 2018: E_h = 219474.6313632 cm^-1).
const WAVENUMBER: f64 = 1. / 219_474.631_363_2;

fn build(
    ctx: &Context,
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    relativity: &str,
    level: u8,
) -> MolecularIntegrals {
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions,
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"relativity":"{relativity}"}}"#
    );
    MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None).unwrap()
}

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-9,
        max_iterations: 150,
        ..Default::default()
    }
}

fn hydrogen_cation(ctx: &Context) -> MolecularIntegrals {
    build(ctx, &[1, 1], vec![[7., 7., 6.], [7., 7., 8.]], "none", 0)
}

/// The energy of the one-electron hydrogen molecule ion with its spin along `axis` by the spinor SCF
/// (a state whose aufbau filling is the magnetic one: a neutral triplet would relax to the singlet).
fn spinor_energy(integrals: &MolecularIntegrals, functional: &str, axis: [f64; 3]) -> f64 {
    let norm = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    let moment = axis.map(|v| 0.5 * v / norm);
    let state = integrals
        .spinor_kohn_sham_noncollinear(functional, 1, &[moment, moment], None, &options())
        .unwrap();
    assert!(state.converged, "{functional} spinor SCF along {axis:?}");
    state.electronic_energy
}

fn collinear_and_rotated(functional: &str) -> (f64, f64, f64) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = hydrogen_cation(&ctx);
    let unrestricted = integrals
        .kohn_sham(functional, [1, 0], true, &options())
        .unwrap();
    assert!(unrestricted.converged);
    let along_z = spinor_energy(&integrals, functional, [0., 0., 1.]);
    let tilted = spinor_energy(&integrals, functional, [1., 2., 2.]);
    println!(
        "{functional}: unrestricted {:.10} spinor z {along_z:.10} tilted {tilted:.10}",
        unrestricted.electronic_energy
    );
    (unrestricted.electronic_energy, along_z, tilted)
}

#[test]
fn a_collinear_moment_reproduces_the_unrestricted_lda_energy_and_the_axis_does_not_matter() {
    let (uks, z, tilted) = collinear_and_rotated("lda");
    assert!((z - uks).abs() < 1e-7, "spinor {z} vs unrestricted {uks}");
    assert!(
        (tilted - z).abs() < 1e-7,
        "rotated axis {tilted} vs z axis {z}"
    );
}

#[test]
fn a_collinear_moment_reproduces_the_unrestricted_pbe_energy_and_the_axis_does_not_matter() {
    let (uks, z, tilted) = collinear_and_rotated("pbe");
    assert!((z - uks).abs() < 1e-7, "spinor {z} vs unrestricted {uks}");
    assert!(
        (tilted - z).abs() < 1e-7,
        "rotated axis {tilted} vs z axis {z}"
    );
}

/// The splitting of the occupied p shell of a closed-shell noble-gas atom: the top two of the
/// six levels below the highest four are the j = 1/2 pair, the highest four the j = 3/2 quartet.
fn p_splitting(z: u8, relativity: &str) -> (f64, f64, f64) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = build(&ctx, &[z], vec![[7., 7., 7.]], relativity, 0);
    let state = integrals
        .spinor_kohn_sham("lda", usize::from(z), &options())
        .unwrap();
    assert!(state.converged);
    let e = &state.energies[0];
    let top = usize::from(z);
    let (lower, upper) = (e[top - 6..top - 4].to_vec(), e[top - 4..top].to_vec());
    let spread = |v: &[f64]| {
        v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min)
    };
    let split = upper.iter().sum::<f64>() / 4. - lower.iter().sum::<f64>() / 2.;
    println!(
        "Z={z} {relativity}: p3/2 - p1/2 = {split:.6e} Eh ({:.1} cm^-1); spreads {:.2e} {:.2e}",
        split / WAVENUMBER,
        spread(&lower),
        spread(&upper)
    );
    (split, spread(&lower), spread(&upper))
}

#[test]
fn the_zora_spin_orbit_term_splits_the_argon_3p_shell_with_the_measured_sign_and_size() {
    // Ar II 3s2 3p5 2P0 1/2 - 2P0 3/2 = 1431.583 cm^-1 (NIST Atomic Spectra Database, Ar II).
    let reference = 1431.583 * WAVENUMBER;
    let (split, lower, upper) = p_splitting(18, "scalar");
    assert!(
        split > 0.,
        "j = 3/2 lies above j = 1/2 for a p electron: {split}"
    );
    assert!(
        lower < 0.05 * split && upper < 0.2 * split,
        "{lower} {upper}"
    );
    assert!(
        split > 0.4 * reference && split < 2.5 * reference,
        "{split} vs the measured ion splitting {reference}"
    );
}

#[test]
fn the_zora_spin_orbit_term_splits_the_krypton_4p_shell_with_the_measured_sign_and_size() {
    // Kr II 4s2 4p5 2P0 1/2 - 2P0 3/2 = 5370.1 cm^-1 (NIST Atomic Spectra Database, Kr II).
    let reference = 5370.1 * WAVENUMBER;
    let (split, lower, upper) = p_splitting(36, "scalar");
    assert!(split > 0., "{split}");
    assert!(
        lower < 0.05 * split && upper < 0.2 * split,
        "{lower} {upper}"
    );
    assert!(
        split > 0.4 * reference && split < 2.5 * reference,
        "{split} vs the measured ion splitting {reference}"
    );
}

#[test]
fn the_zora_spin_orbit_term_splits_the_xenon_5p_shell_with_the_measured_sign_and_size() {
    // Xe II 5s2 5p5 2P0 1/2 - 2P0 3/2 = 9068.0 cm^-1 (NIST Atomic Spectra Database, Xe II).
    let reference = 9068.0 * WAVENUMBER;
    let (split, lower, upper) = p_splitting(54, "scalar");
    assert!(split > 0., "{split}");
    assert!(
        lower < 0.05 * split && upper < 0.2 * split,
        "{lower} {upper}"
    );
    assert!(
        split > 0.4 * reference && split < 2.5 * reference,
        "{split} vs the measured ion splitting {reference}"
    );
}

#[test]
fn the_float32_spin_orbit_splitting_is_the_float64_one() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = build(&ctx, &[18], vec![[7., 7., 7.]], "scalar", 0);
    let narrow = wide.converted::<f32>().unwrap();
    let loose = ScfOptions {
        tolerance: 1e-5,
        max_iterations: 150,
        ..Default::default()
    };
    let splitting = |levels: Vec<f64>| {
        levels[14..18].iter().sum::<f64>() / 4. - levels[12..14].iter().sum::<f64>() / 2.
    };
    let a = wide.spinor_kohn_sham("lda", 18, &options()).unwrap();
    let b = narrow.spinor_kohn_sham("lda", 18, &loose).unwrap();
    assert!(a.converged && b.converged);
    let (s64, s32) = (
        splitting(a.energies[0].clone()),
        splitting(b.energies[0].iter().map(|&v| f64::from(v)).collect()),
    );
    println!("float64 {s64:.6e} float32 {s32:.6e}");
    assert!(
        (s32 - s64).abs() < 0.02 * s64,
        "float32 {s32} against float64 {s64}"
    );
}

#[test]
fn a_nonrelativistic_basis_has_no_spin_orbit_splitting() {
    let (split, _, _) = p_splitting(18, "none");
    assert!(split.abs() < 1e-6, "{split}");
}

#[test]
fn the_float32_spinor_energy_is_the_float64_one_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = hydrogen_cation(&ctx);
    let narrow = wide.converted::<f32>().unwrap();
    let tilted = [[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]];
    let loose = ScfOptions {
        tolerance: 1e-5,
        max_iterations: 150,
        ..Default::default()
    };
    let e64 = wide
        .spinor_kohn_sham_noncollinear("lda", 1, &tilted, None, &options())
        .unwrap();
    let e32 = narrow
        .spinor_kohn_sham_noncollinear("lda", 1, &tilted, None, &loose)
        .unwrap();
    println!(
        "float64 {} float32 {}",
        e64.electronic_energy, e32.electronic_energy
    );
    assert!(e64.converged && e32.converged);
    assert!(
        (f64::from(e32.electronic_energy) - e64.electronic_energy).abs() < 2e-4,
        "float32 {} against float64 {}",
        e32.electronic_energy,
        e64.electronic_energy
    );
}

/// The force on the second atom along the bond of a spinor state of the all-electron route.
fn bond_force(
    integrals: &MolecularIntegrals,
    state: &mandacaru_molecular::MeanField,
) -> (f64, f64) {
    let g = integrals.gradient(state).unwrap();
    let t = g.total.as_slice();
    (t[5], t[2] + t[5])
}

#[test]
fn the_spinor_force_of_a_collinear_moment_is_the_unrestricted_force_for_any_axis() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = build(&ctx, &[1, 1], vec![[7., 7., 6.], [7., 7., 8.2]], "none", 0);
    let tight = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 150,
        ..Default::default()
    };
    let unrestricted = integrals.kohn_sham("pbe", [1, 0], true, &tight).unwrap();
    assert!(unrestricted.converged);
    let (reference, _) = bond_force(&integrals, &unrestricted);
    for axis in [[0., 0., 0.5], [0.15, 0.2, 0.4]] {
        let state = integrals
            .spinor_kohn_sham_noncollinear("pbe", 1, &[axis, axis], None, &tight)
            .unwrap();
        assert!(state.converged);
        let (force, net) = bond_force(&integrals, &state);
        println!("axis {axis:?}: spinor {force:.10} unrestricted {reference:.10} net {net:.2e}");
        assert!(
            (force - reference).abs() < 1e-6,
            "spinor force {force} against the unrestricted {reference}"
        );
        assert!(net.abs() < 1e-5, "the pair has no net force: {net}");
    }
    // The one-electron bond is stretched past its minimum: the energy rises with the distance.
    assert!(reference > 0.);
}

#[test]
fn the_open_shell_bromine_atom_with_spin_orbit_converges_with_the_hole_in_the_upper_sublevels() {
    // The 4p^5 atom: a hole among the near-degenerate spin-orbit sublevels of the p shell (a flat
    // orientation mode) kept the integer-occupation iteration creeping for hundreds of steps.
    // The spin-orbit term puts the j = 1/2 pair of the 4p shell below the j = 3/2 group, so the
    // hole of the halogen sits in the upper four-fold group and the lower pair is full.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = build(&ctx, &[35], vec![[7., 7., 7.]], "scalar", 0);
    let state = integrals.spinor_kohn_sham("lda", 35, &options()).unwrap();
    assert!(state.converged, "{} iterations", state.iterations.len());
    let e = &state.energies[0];
    // Levels 30 and 31 are the 4p1/2 pair, 32..35 the 4p3/2 group (34 occupied, 35 the hole).
    let (gap, spread) = (e[32] - e[31], e[35] - e[32]);
    assert!(gap > 0. && spread > 0., "{gap} {spread}");
}

fn hydrogen_bromide(ctx: &Context, bond: f64) -> MolecularIntegrals {
    build(
        ctx,
        &[35, 1],
        vec![[7., 7., 7.], [7., 7., 7. + bond]],
        "scalar",
        0,
    )
}

#[test]
fn the_spin_orbit_force_of_hydrogen_bromide_restores_the_stretched_bond_and_leaves_no_net_force() {
    // Experiment: r_e(HBr) = 1.4144 Angstrom = 2.673 Bohr (NIST CCCBDB); a bond of 2.9 Bohr is
    // stretched, so the energy rises with the distance and the force pulls the hydrogen back.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = hydrogen_bromide(&ctx, 2.9);
    let state = integrals.spinor_kohn_sham("lda", 36, &options()).unwrap();
    assert!(state.converged);
    let (force, net) = bond_force(&integrals, &state);
    println!("HBr spinor force on H {force:.8} net {net:.2e}");
    assert!(force > 0.02 && force < 0.08, "{force}");
    assert!(net.abs() < 1e-5, "no net force on the molecule: {net}");
    // The spin-orbit term of the heavy atom changes the force by a small amount against the
    // collinear (spin-orbit-free) scalar-relativistic state: its sign is that of the splitting
    // lowering the energy of the bonding p shell.
    let collinear = integrals
        .kohn_sham("lda", [18, 18], false, &options())
        .unwrap();
    assert!(collinear.converged);
    let (plain, _) = bond_force(&integrals, &collinear);
    println!(
        "collinear force on H {plain:.8}; spin-orbit shift {:.3e}",
        force - plain
    );
    assert!(force != plain && (force - plain).abs() < 2e-3);
}

#[test]
fn the_float32_spin_orbit_force_is_the_float64_one_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = hydrogen_bromide(&ctx, 2.9);
    let narrow = wide.converted::<f32>().unwrap();
    let loose = ScfOptions {
        tolerance: 1e-4,
        max_iterations: 150,
        ..Default::default()
    };
    let a = wide.spinor_kohn_sham("lda", 36, &options()).unwrap();
    let b = narrow.spinor_kohn_sham("lda", 36, &loose).unwrap();
    assert!(a.converged && b.converged);
    let (f64_force, _) = bond_force(&wide, &a);
    let g = narrow.gradient(&b).unwrap();
    let f32_force = f64::from(g.total.as_slice()[5]);
    println!("float64 {f64_force:.8} float32 {f32_force:.8}");
    assert!(
        (f32_force - f64_force).abs() < 2e-4,
        "float32 {f32_force} against float64 {f64_force}"
    );
}

/// The dihydrogen molecule anion (three electrons, a doublet) stretched past its minimum, with an
/// optional `+U` request on the hydrogen 1s shells.
fn anion(ctx: &Context, request: Option<&str>) -> MolecularIntegrals {
    let base = build(ctx, &[1, 1], vec![[7., 7., 6.], [7., 7., 8.1]], "none", 0);
    match request {
        Some(text) => base
            .with_atomic_hubbard(&mandacaru_models::hubbard_request::Request::parse(text).unwrap())
            .unwrap(),
        None => base,
    }
}

fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        max_iterations: 200,
        ..Default::default()
    }
}

/// The energy and the force on the second atom along the bond of the unrestricted state and of the
/// spinor state with tilted moments, in that order.
fn unrestricted_and_spinor(functional: &str, request: Option<&str>) -> ((f64, f64), (f64, f64)) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = anion(&ctx, request);
    let uks = integrals
        .kohn_sham(functional, [2, 1], true, &tight())
        .unwrap();
    assert!(uks.converged);
    let moments = [[0.15, 0.2, 0.3], [-0.1, 0.25, 0.3]];
    let spinor = integrals
        .spinor_kohn_sham_noncollinear(functional, -1, &moments, None, &tight())
        .unwrap();
    assert!(spinor.converged);
    let (f_uks, _) = bond_force(&integrals, &uks);
    let (f_spinor, net) = bond_force(&integrals, &spinor);
    println!(
        "{functional}: unrestricted E {:.9} F {f_uks:.9}; spinor E {:.9} F {f_spinor:.9} net {net:.1e}",
        uks.electronic_energy, spinor.electronic_energy
    );
    assert!(net.abs() < 1e-5, "the pair has no net force: {net}");
    (
        (uks.electronic_energy, f_uks),
        (spinor.electronic_energy, f_spinor),
    )
}

fn assert_same_state(label: &str, uks: (f64, f64), spinor: (f64, f64)) {
    assert!(
        (uks.0 - spinor.0).abs() < 1e-7,
        "{label}: spinor energy {} against unrestricted {}",
        spinor.0,
        uks.0
    );
    assert!(
        (uks.1 - spinor.1).abs() < 1e-6,
        "{label}: spinor force {} against unrestricted {}",
        spinor.1,
        uks.1
    );
}

#[test]
fn a_tilted_moment_with_a_global_hybrid_is_the_unrestricted_energy_and_force() {
    let (uks, spinor) = unrestricted_and_spinor("pbe0", None);
    assert_same_state("pbe0", uks, spinor);
    assert!(
        uks.1 < 0.,
        "the stretched anion bond pulls the upper atom back down"
    );
}

#[test]
fn a_tilted_moment_with_hse06_is_the_unrestricted_energy_and_force() {
    let (uks, spinor) = unrestricted_and_spinor("hse06", None);
    assert_same_state("hse06", uks, spinor);
}

#[test]
fn a_tilted_moment_with_r2scan_is_the_unrestricted_energy_and_force() {
    let (uks, spinor) = unrestricted_and_spinor("r2scan", None);
    assert_same_state("r2scan", uks, spinor);
}

#[test]
fn a_tilted_moment_with_hubbard_shells_is_the_unrestricted_energy_and_force() {
    let (uks, spinor) = unrestricted_and_spinor("pbe", Some(r#"{"H": {"l": "s", "U": 4.0}}"#));
    assert_same_state("pbe+U", uks, spinor);
    let (plain, _) = unrestricted_and_spinor("pbe", None);
    assert!(
        (uks.1 - plain.1).abs() > 1e-4,
        "the +U term moves the force: {} against {}",
        uks.1,
        plain.1
    );
}

#[test]
fn generalized_hartree_fock_of_the_anion_is_the_unrestricted_energy_and_force() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = anion(&ctx, None);
    let uhf = integrals.mean_field("uhf", [2, 1], &tight()).unwrap();
    let ghf = integrals.mean_field("ghf", [2, 1], &tight()).unwrap();
    assert!(uhf.converged && ghf.converged);
    let (f_uhf, _) = bond_force(&integrals, &uhf);
    let (f_ghf, net) = bond_force(&integrals, &ghf);
    println!(
        "uhf E {:.9} F {f_uhf:.9}; ghf E {:.9} F {f_ghf:.9} net {net:.1e}",
        uhf.electronic_energy, ghf.electronic_energy
    );
    assert!(net.abs() < 1e-5, "{net}");
    assert!(
        ghf.electronic_energy <= uhf.electronic_energy + 1e-9,
        "the generalized state is not above the unrestricted one"
    );
    assert!(
        (ghf.electronic_energy - uhf.electronic_energy).abs() < 1e-7
            && (f_ghf - f_uhf).abs() < 1e-6,
        "ghf {f_ghf} against uhf {f_uhf}"
    );
}

/// One functional to a test: the two together ran past a test's time on a loaded machine.
#[test]
fn the_float32_hybrid_spinor_state_is_the_float64_one_to_float32_accuracy() {
    float32_spinor_state_follows_float64("pbe0");
}

#[test]
fn the_float32_meta_gga_spinor_state_is_the_float64_one_to_float32_accuracy() {
    float32_spinor_state_follows_float64("r2scan");
}

fn float32_spinor_state_follows_float64(functional: &str) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = hydrogen_cation(&ctx);
    let narrow = wide.converted::<f32>().unwrap();
    let tilted = [[0.3, 0.0, 0.4], [0.3, 0.0, 0.4]];
    let loose = ScfOptions {
        tolerance: 1e-4,
        max_iterations: 150,
        ..Default::default()
    };
    let a = wide
        .spinor_kohn_sham_noncollinear(functional, 1, &tilted, None, &options())
        .unwrap();
    let b = narrow
        .spinor_kohn_sham_noncollinear(functional, 1, &tilted, None, &loose)
        .unwrap();
    assert!(a.converged && b.converged, "{functional}");
    let (f64_force, _) = bond_force(&wide, &a);
    let g = narrow.gradient(&b).unwrap();
    let f32_force = f64::from(g.total.as_slice()[5]);
    println!(
        "{functional}: float64 E {:.8} F {f64_force:.8}; float32 E {:.8} F {f32_force:.8}",
        a.electronic_energy, b.electronic_energy
    );
    assert!(
        (f64::from(b.electronic_energy) - a.electronic_energy).abs() < 5e-4,
        "{functional}: float32 energy {} against float64 {}",
        b.electronic_energy,
        a.electronic_energy
    );
    assert!(
        (f32_force - f64_force).abs() < 5e-4,
        "{functional}: float32 force {f32_force} against float64 {f64_force}"
    );
}
