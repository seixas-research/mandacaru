//! PAW XAS / XANES verification tests:
//! 1. CO molecule C K-edge (hch1s TP-DFT + Delta-SCF onset alignment): pi* (x,y) vs sigma* (z) anisotropy.
//! 2. Graphene 2x1x1 supercell C K-edge (hch1s + absorbing_atom symmetry breaking): pi* (z) vs sigma* (x,y).

use mandacaru_math::Context;
use mandacaru_models::relativity::Treatment;
use mandacaru_paw::{
    generate::core_hole::{generate_core_hole, CoreHole},
    record::PawDataset,
};
use mandacaru_periodic::{
    bloch_mesh::{MeshIndex, Sampler},
    optics::xas::{radial_dipole_integral, xas, Broadening, XasRequest},
    setup::parse::{create_setup, AtomSpec, SetupInput},
    solver::Options,
};
use nalgebra::Matrix3;
use std::sync::Arc;

const HA_TO_EV: f64 = 27.211_386_245_988;

fn solve_with_basis(
    ctx: &Context,
    lattice: Matrix3<f64>,
    grid_shape: [usize; 3],
    atoms: Vec<AtomSpec>,
    datasets: Vec<Arc<PawDataset>>,
    mesh_size: [usize; 3],
    charge: Option<f64>,
    symmetry: bool,
    basis_size: &str,
) -> (
    Arc<mandacaru_periodic::setup::PeriodicSetup>,
    Arc<mandacaru_periodic::Crystal>,
    Arc<mandacaru_periodic::PeriodicResult>,
) {
    let input = SetupInput {
        lattice,
        grid_shape,
        atoms,
        kpoints_frac: Vec::new(),
        weights: Vec::new(),
        mesh: Some((mesh_size, true)),
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: basis_size.into(),
        spinor: false,
        spin: false,
        symmetry,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: None,
        hubbard_u: None,
        charge,
        recipes: None,
        projector_basis: "raw".into(),
    };
    let setup = Arc::new(create_setup(ctx, input, datasets).unwrap());
    let crystal = Arc::new(setup.build(ctx).unwrap());
    let state = Arc::new(
        crystal
            .solve(&Options {
                tolerance: 1e-8,
                density_tolerance: 1e-6,
                width: 1e-4,
                ..Options::default()
            })
            .unwrap(),
    );
    assert!(state.converged, "XAS SCF did not converge");
    (setup, crystal, state)
}

/// [`solve_with_basis`] in the DZP basis.
fn solve_with_datasets(
    ctx: &Context,
    lattice: Matrix3<f64>,
    grid_shape: [usize; 3],
    atoms: Vec<AtomSpec>,
    datasets: Vec<Arc<PawDataset>>,
    mesh_size: [usize; 3],
    charge: Option<f64>,
    symmetry: bool,
) -> (
    Arc<mandacaru_periodic::setup::PeriodicSetup>,
    Arc<mandacaru_periodic::Crystal>,
    Arc<mandacaru_periodic::PeriodicResult>,
) {
    solve_with_basis(
        ctx, lattice, grid_shape, atoms, datasets, mesh_size, charge, symmetry, "DZP",
    )
}

#[test]
fn co_c_k_edge_hch1s_pi_star_and_dscf_alignment() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let l = 12.0; // cubic box (Bohr)
    let lattice = Matrix3::new(l, 0.0, 0.0, 0.0, l, 0.0, 0.0, 0.0, l);
    let grid = [16, 16, 16];
    let dz = 2.132 / l; // 1.128 A bond along z
    let atoms = vec![
        AtomSpec {
            species: 0,
            symbol: "C".into(),
            fractional: [0.5, 0.5, 0.5 - 0.5 * dz],
            moment: 0.0,
        },
        AtomSpec {
            species: 1,
            symbol: "O".into(),
            fractional: [0.5, 0.5, 0.5 + 0.5 * dz],
            moment: 0.0,
        },
    ];

    let c_gs = Arc::new(
        generate_core_hole(
            &ctx,
            "C",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("gs").unwrap(),
        )
        .unwrap()
        .dataset,
    );
    let c_hch = Arc::new(
        generate_core_hole(
            &ctx,
            "C",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("hch1s").unwrap(),
        )
        .unwrap()
        .dataset,
    );
    let c_xch = Arc::new(
        generate_core_hole(
            &ctx,
            "C",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("xch1s").unwrap(),
        )
        .unwrap()
        .dataset,
    );
    let o_gs = Arc::new(
        generate_core_hole(
            &ctx,
            "O",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("gs").unwrap(),
        )
        .unwrap()
        .dataset,
    );

    let (_, _, state_gs) = solve_with_datasets(
        &ctx,
        lattice,
        grid,
        atoms.clone(),
        vec![c_gs.clone(), o_gs.clone()],
        [1, 1, 1],
        None,
        false,
    );
    let (_, _, state_xch) = solve_with_datasets(
        &ctx,
        lattice,
        grid,
        atoms.clone(),
        vec![c_xch.clone(), o_gs.clone()],
        [1, 1, 1],
        None,
        false,
    );
    let e_ref_gs = c_gs.energies["atom_total"] - c_gs.energies["pseudo_atom"];
    let e_ref_xch = c_xch.energies["atom_total"] - c_xch.energies["pseudo_atom"];
    let dscf_onset_ha = (state_xch.energy + e_ref_xch) - (state_gs.energy + e_ref_gs);
    eprintln!(
        "CO C K-edge Delta-SCF: dE_mol={:.3} eV, dE_ref={:.3} eV, onset={:.3} eV (lit. ~287.4 eV)",
        (state_xch.energy - state_gs.energy) * HA_TO_EV,
        (e_ref_xch - e_ref_gs) * HA_TO_EV,
        dscf_onset_ha * HA_TO_EV
    );
    assert!(
        (dscf_onset_ha * HA_TO_EV - 287.4).abs() < 15.0,
        "CO C 1s Delta-SCF onset out of physical range: {:.2} eV",
        dscf_onset_ha * HA_TO_EV
    );

    let (setup_hch, crystal_hch, state_hch) = solve_with_datasets(
        &ctx,
        lattice,
        grid,
        atoms,
        vec![c_hch, o_gs],
        [1, 1, 1],
        None,
        false,
    );
    let sampler = Sampler::new(&crystal_hch, &state_hch, &setup_hch).unwrap();
    let mesh = MeshIndex::new([1, 1, 1], [0.0; 3]).unwrap();

    let n_e = 121;
    let e_min = dscf_onset_ha - 5.0 / HA_TO_EV;
    let e_max = dscf_onset_ha + 25.0 / HA_TO_EV;
    let energies_ha: Vec<f64> = (0..n_e)
        .map(|i| e_min + (e_max - e_min) * (i as f64) / ((n_e - 1) as f64))
        .collect();

    let res = xas(
        &sampler,
        &mesh,
        &XasRequest {
            absorbing_atom: 0,
            core_hole: CoreHole::parse("hch1s").unwrap(),
            energies_ha,
            broadening: Broadening::LorentzianRamp {
                fwhm_0: 0.5 / HA_TO_EV,
                fwhm_max: 3.0 / HA_TO_EV,
                e_onset: Some(dscf_onset_ha + 5.0 / HA_TO_EV),
                e_ramp_end: Some(dscf_onset_ha + 15.0 / HA_TO_EV),
            },
            dscf_onset_ha: Some(dscf_onset_ha),
            polarization: Some([1.0, 0.0, 0.0]),
        },
    )
    .unwrap();

    // The lowest dipole-allowed transition in CO (aligned along z) is 1s -> 2pi* (x, y polarized).
    let mut allowed: Vec<_> = res
        .transitions
        .iter()
        .filter(|t| t.osc_iso > 1e-6)
        .collect();
    allowed.sort_by(|a, b| a.energy_ha.total_cmp(&b.energy_ha));
    let pi_star = allowed[0];
    eprintln!(
        "CO C K-edge pi* stick: E={:.3} eV, osc_x={:.5}, osc_y={:.5}, osc_z={:.5}",
        pi_star.energy_ha * HA_TO_EV,
        pi_star.osc_x,
        pi_star.osc_y,
        pi_star.osc_z
    );
    assert!(
        pi_star.osc_x + pi_star.osc_y > 10.0 * pi_star.osc_z.max(1e-12),
        "CO 1s->2pi* must be perpendicular to the C-O z-axis"
    );
    assert!(res.to_txt().contains("[XAS / XANES]"));
    assert!(res
        .to_csv()
        .contains("energy_ev,sigma_x,sigma_y,sigma_z,sigma_iso"));
    assert!(res.sticks_csv().contains("osc_iso"));
    assert!(res.to_json().unwrap().contains("sigma_iso"));
}

/// CO along the cell diagonal `(1, 1, 1) / sqrt(3)`: the 1s -> 2pi* transition is dipole-allowed
/// only perpendicular to the bond, so its strength along the bond vanishes while its isotropic
/// strength does not. A polarized cross-section built from the diagonal `sum_a e_a^2 osc_a` (the
/// formula until 2026-12-14) gives the isotropic value along this bond; the strength
/// `|e . <f|r|c>|^2` keeps the cross terms of the amplitudes and does not depend on how the
/// molecule sits in the cell. The Cartesian amplitudes are right only if the projectors' complex
/// harmonics are read as such: a dipole table in real harmonics gave this bond the isotropic
/// strength even with the cross terms kept. The ramp bounds are left to the spectrum (`None`), which places
/// them at its onset.
#[test]
fn a_tilted_co_absorbs_its_pi_star_only_across_the_bond() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let l = 12.0;
    let lattice = Matrix3::new(l, 0.0, 0.0, 0.0, l, 0.0, 0.0, 0.0, l);
    let d = 2.132 / l / 3f64.sqrt() / 2.0;
    let atom = |species: usize, symbol: &str, sign: f64| AtomSpec {
        species,
        symbol: symbol.into(),
        fractional: [0.5 + sign * d; 3],
        moment: 0.0,
    };
    let dataset = |symbol: &str, hole: &str| {
        Arc::new(
            generate_core_hole(
                &ctx,
                symbol,
                "pbe",
                Treatment::Scalar,
                &CoreHole::parse(hole).unwrap(),
            )
            .unwrap()
            .dataset,
        )
    };
    let (setup, crystal, state) = solve_with_datasets(
        &ctx,
        lattice,
        [16, 16, 16],
        vec![atom(0, "C", -1.0), atom(1, "O", 1.0)],
        vec![dataset("C", "hch1s"), dataset("O", "gs")],
        [1, 1, 1],
        None,
        false,
    );
    let sampler = Sampler::new(&crystal, &state, &setup).unwrap();
    let mesh = MeshIndex::new([1, 1, 1], [0.0; 3]).unwrap();
    let axis = [1.0, 1.0, 1.0];
    let res = xas(
        &sampler,
        &mesh,
        &XasRequest {
            absorbing_atom: 0,
            core_hole: CoreHole::parse("hch1s").unwrap(),
            energies_ha: vec![10.0, 10.5, 11.0],
            broadening: Broadening::LorentzianRamp {
                fwhm_0: 0.5 / HA_TO_EV,
                fwhm_max: 3.0 / HA_TO_EV,
                e_onset: None,
                e_ramp_end: None,
            },
            dscf_onset_ha: None,
            polarization: Some(axis),
        },
    )
    .unwrap();
    let mut allowed: Vec<_> = res
        .transitions
        .iter()
        .filter(|t| t.osc_iso > 1e-6)
        .collect();
    allowed.sort_by(|a, b| a.energy_ha.total_cmp(&b.energy_ha));
    // The pi* pair is the lowest allowed doublet.
    let pi: Vec<_> = allowed.iter().take(2).collect();
    let (along, iso): (f64, f64) = pi
        .iter()
        .fold((0.0, 0.0), |(p, i), t| (p + t.osc_pol, i + t.osc_iso));
    eprintln!("tilted CO pi*: strength along the bond {along:.3e}, isotropic {iso:.3e}");
    assert!(
        along < 1e-12 * iso,
        "pi* along the bond {along:.3e} against isotropic {iso:.3e}"
    );
    // The next allowed transition, 1s -> sigma*, is polarized along the bond: all of its strength
    // lies along `e`, three times the isotropic one. (Before 2026-12-14 the projector harmonics
    // were read as real ones, and this transition showed one third of that.)
    // With the empty d channel of carbon and oxygen in the datasets (since 2026-12-15, the recipe
    // of `Recipe::for_dataset` is the library's), a weak perpendicular transition (isotropic
    // 1.9e-3 against 0.197 of the pi* pair, none along the bond) lies between the pi* pair and
    // sigma*: the sigma* line is the first one past the pair with strength along the bond.
    for t in allowed.iter().take(5) {
        eprintln!(
            "allowed {:.4} Ha: isotropic {:.3e}, along the bond {:.3e}",
            t.energy_ha, t.osc_iso, t.osc_pol
        );
    }
    let sigma = allowed
        .iter()
        .skip(2)
        .find(|t| t.osc_pol > 1e-3 * 3.0 * t.osc_iso)
        .expect("a transition polarized along the bond past the pi* pair");
    assert!(
        (sigma.osc_pol - 3.0 * sigma.osc_iso).abs() < 1e-6 * sigma.osc_iso,
        "sigma* along the bond {:.6e} against three times isotropic {:.6e}",
        sigma.osc_pol,
        3.0 * sigma.osc_iso
    );
    // The strengths along the three axes still add to three times the isotropic one.
    for t in &pi {
        assert!((t.osc_x + t.osc_y + t.osc_z - 3.0 * t.osc_iso).abs() < 1e-12 * t.osc_iso.max(1.0));
    }
    assert_eq!(res.sigma_pol.as_ref().map(Vec::len), Some(3));
}

/// The dataset records the electrons left in the core subshell, so a spectrum requested with a
/// hole the dataset was not generated with is told apart by name: it runs as the dataset's own
/// calculation and the result carries a warning. The half hole (hch) dataset of carbon answers
/// neither the full hole (fch) nor the ground state, and a ground-state dataset answers no hole;
/// the matching request carries no warning.
#[test]
fn a_core_hole_the_dataset_was_not_generated_with_warns_by_name_and_runs() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let l = 12.0;
    let lattice = Matrix3::new(l, 0.0, 0.0, 0.0, l, 0.0, 0.0, 0.0, l);
    let d = 2.132 / l / 3f64.sqrt() / 2.0;
    let atom = |species: usize, symbol: &str, sign: f64| AtomSpec {
        species,
        symbol: symbol.into(),
        fractional: [0.5 + sign * d; 3],
        moment: 0.0,
    };
    let dataset = |symbol: &str, hole: &str| {
        Arc::new(
            generate_core_hole(
                &ctx,
                symbol,
                "pbe",
                Treatment::Scalar,
                &CoreHole::parse(hole).unwrap(),
            )
            .unwrap()
            .dataset,
        )
    };
    let request = |hole: &str| XasRequest {
        absorbing_atom: 0,
        core_hole: CoreHole::parse(hole).unwrap(),
        energies_ha: vec![10.0],
        broadening: Broadening::Gaussian { fwhm: 0.01 },
        dscf_onset_ha: None,
        polarization: None,
    };
    // The datasets are generated once, and each is solved once: the half-hole dataset is asked for
    // a hole it was not generated with (full, and none), the ground-state dataset for the half
    // hole. The warning names the dataset's own hole; the matching request has none.
    let oxygen = dataset("O", "gs");
    for (written, asked) in [("hch1s", "fch1s"), ("gs", "hch1s")] {
        let (setup, crystal, state) = solve_with_basis(
            &ctx,
            lattice,
            [12, 12, 12],
            vec![atom(0, "C", -1.0), atom(1, "O", 1.0)],
            vec![dataset("C", written), oxygen.clone()],
            [1, 1, 1],
            None,
            false,
            "SZ",
        );
        let sampler = Sampler::new(&crystal, &state, &setup).unwrap();
        let mesh = MeshIndex::new([1, 1, 1], [0.0; 3]).unwrap();
        let mismatched = xas(&sampler, &mesh, &request(asked)).unwrap();
        assert_eq!(mismatched.warnings.len(), 1, "{written} dataset, {asked}");
        assert!(
            mismatched.warnings[0].contains("the spectrum is that of the dataset's own hole"),
            "{written} dataset, {asked} requested: {}",
            mismatched.warnings[0]
        );
        assert!(!mismatched.transitions.is_empty());
        assert!(xas(&sampler, &mesh, &request(written))
            .unwrap()
            .warnings
            .is_empty());
    }
}

#[test]
fn graphene_supercell_k_edge_polarization_and_symmetry() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // 2x1x1 graphene supercell (4 C atoms): a_1 = 2 * 4.65 = 9.30 Bohr, a_2 = 4.65 Bohr at 60
    // degrees, c = 14.0 Bohr. It was 2x2x1 (8 atoms, 2x2 mesh, 29.6 s); with the empty d channel
    // of carbon in the dataset (2026-12-15) that took 66 s, and Gamma only 45 s, against the
    // 30 s limit (41 s at 4 atoms). The SCF is in the SZ basis; the checks are of polarization.
    // The absorbing atom still breaks the symmetry of the cell.
    let ap = 4.65;
    let c = 14.0;
    let lattice = Matrix3::new(
        2.0 * ap,
        0.5 * ap,
        0.0,
        0.0,
        0.5 * 3.0f64.sqrt() * ap,
        0.0,
        0.0,
        0.0,
        c,
    );
    let grid = [16, 8, 18];
    let mut atoms = Vec::with_capacity(4);
    for i in 0..2 {
        for &sub in &[1.0 / 3.0, 2.0 / 3.0] {
            let idx = atoms.len();
            atoms.push(AtomSpec {
                // Atom 0 gets its own species (hch1s); atoms 1..4 share standard C species.
                species: usize::from(idx != 0),
                symbol: "C".into(),
                fractional: [(i as f64 + sub) * 0.5, sub, 0.5],
                moment: 0.0,
            });
        }
    }

    let c_hch = Arc::new(
        generate_core_hole(
            &ctx,
            "C",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("hch1s").unwrap(),
        )
        .unwrap()
        .dataset,
    );
    let c_gs = Arc::new(
        generate_core_hole(
            &ctx,
            "C",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("gs").unwrap(),
        )
        .unwrap()
        .dataset,
    );

    let (setup, crystal, state) = solve_with_basis(
        &ctx,
        lattice,
        grid,
        atoms,
        vec![c_hch, c_gs],
        [1, 2, 1],
        None,
        true,
        "SZ",
    );
    assert_ne!(setup.atoms_species[0], setup.atoms_species[1]);
    // With absorbing atom 0 distinct from atoms 1..4, symmetry cannot map atom 0 onto other C atoms.
    assert!(crystal.points.len() >= 2);

    let sampler = Sampler::new(&crystal, &state, &setup).unwrap();
    let mesh = MeshIndex::new([1, 2, 1], [0.0; 3]).unwrap();
    let mut energies_ha = Vec::with_capacity(101);
    let e0 = 9.0;
    for i in 0..101 {
        energies_ha.push(e0 + (i as f64) * 0.02);
    }

    let res = xas(
        &sampler,
        &mesh,
        &XasRequest {
            absorbing_atom: 0,
            core_hole: CoreHole::parse("hch1s").unwrap(),
            energies_ha,
            broadening: Broadening::Gaussian {
                fwhm: 0.6 / HA_TO_EV,
            },
            dscf_onset_ha: None,
            polarization: Some([0.0, 0.0, 1.0]),
        },
    )
    .unwrap();

    // Find lowest-energy strong pi* transition (must be z-polarized in graphene).
    let mut allowed: Vec<_> = res
        .transitions
        .iter()
        .filter(|t| t.osc_iso > 1e-5)
        .collect();
    allowed.sort_by(|a, b| a.energy_ha.total_cmp(&b.energy_ha));
    let pi_star = allowed[0];
    let has_sigma_star = allowed
        .iter()
        .any(|t| t.energy_ha > pi_star.energy_ha && (t.osc_x + t.osc_y) > 2.0 * t.osc_z);
    eprintln!(
        "Graphene 2x1x1 C K-edge pi* stick: E={:.3} eV, osc_z={:.5} vs osc_xy={:.5}, has_sigma*={has_sigma_star}",
        pi_star.energy_ha * HA_TO_EV,
        pi_star.osc_z,
        0.5 * (pi_star.osc_x + pi_star.osc_y),
    );
    assert!(
        pi_star.osc_z > 5.0 * (pi_star.osc_x + pi_star.osc_y).max(1e-12),
        "Graphene lowest C 1s->pi* peak must be out-of-plane (z) polarized"
    );
    assert!(
        has_sigma_star,
        "Graphene C K-edge must exhibit higher-energy in-plane (sigma*) transitions"
    );
}

/// The radial dipole integral of a partial wave stops at the augmentation sphere: the stored
/// all-electron waves are normalized only there, and a scattering reference at negative energy,
/// integrated outward, grows without bound past it (190 of the 2376 waves of the format 4
/// library do). Two checks on a silicon dataset:
///
/// 1. A compact core (the 1s, whose orbital is 3e-10 at `r_cut`) with the two p waves:
///    the element is the same whether the table ends two nodes past the sphere or runs on, so the
///    cut removes only what is outside the sphere. (A core with a tail at the sphere, the 2p or
///    carbon's 1s, does move by its own tail: 1e-2 to 1e-3, as it should.)
/// 2. The 2p core with the s waves (references peaking at 8.6 and 15.6, the scattering one
///    among them), each given a tail growing as `exp(r)` past 1.5 `r_cut`: the element of the full table is that of the table truncated at 1.5 `r_cut`, and of the
///    untouched wave, while the uncut integral is ruined by the tail.
#[test]
fn a_partial_wave_growing_past_the_sphere_does_not_change_the_dipole_element() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let dataset = generate_core_hole(
        &ctx,
        "Si",
        "pbe",
        Treatment::Scalar,
        &CoreHole::parse("hch2p").unwrap(),
    )
    .unwrap()
    .dataset;
    let r = dataset.r.as_slice();
    let core = |n: u32, l: u32| {
        dataset
            .core_states
            .as_ref()
            .unwrap()
            .iter()
            .find(|s| s.n == n && s.l == l)
            .unwrap()
            .orbital
            .as_slice()
            .to_vec()
    };

    let (u_1s, p) = (core(1, 0), &dataset.channels[&1]);
    for (i, wave) in p.ae_waves.iter().enumerate() {
        let cut = radial_dipole_integral(r, wave.as_slice(), &u_1s, p.r_cut);
        let whole = radial_dipole_integral(r, wave.as_slice(), &u_1s, f64::INFINITY);
        eprintln!("Si 1s -> p wave {i}: cut {cut:.9e}, whole table {whole:.9e}");
        assert!(cut.abs() > 1e-3);
        assert!(
            (cut - whole).abs() < 1e-6 * cut.abs(),
            "p wave {i}: cut {cut:.9e}, whole table {whole:.9e}"
        );
    }

    let (u_2p, sc) = (core(2, 1), &dataset.channels[&0]);
    let truncated = r.partition_point(|&x| x <= 1.5 * sc.r_cut);
    assert!(truncated + 2 < r.len(), "the table must run past 1.5 r_cut");
    for (i, wave) in sc.ae_waves.iter().enumerate() {
        let u = wave.as_slice();
        let cut = radial_dipole_integral(r, u, &u_2p, sc.r_cut);
        assert!(cut.abs() > 1e-3);
        let grown: Vec<f64> = u
            .iter()
            .zip(r)
            .enumerate()
            .map(|(k, (&v, &x))| {
                if k >= truncated {
                    v + 1e6 * (x - 1.5 * sc.r_cut).exp()
                } else {
                    v
                }
            })
            .collect();
        let spoiled = radial_dipole_integral(r, &grown, &u_2p, f64::INFINITY);
        eprintln!("Si 2p -> s wave {i}: cut {cut:.9e}, uncut with the growing tail {spoiled:.3e}");
        assert!(
            (spoiled - cut).abs() > 1e-3 * cut.abs(),
            "the growing tail must ruin the uncut element: {spoiled:.9e} against {cut:.9e}"
        );
        let from_full = radial_dipole_integral(r, &grown, &u_2p, sc.r_cut);
        let from_truncated =
            radial_dipole_integral(&r[..truncated], &grown[..truncated], &u_2p, sc.r_cut);
        assert_eq!(
            from_full, from_truncated,
            "s wave {i}: the tail moved the element"
        );
        assert_eq!(from_full, cut, "s wave {i}: the tail moved the element");
    }
}
