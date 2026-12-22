//! $G_0W_0$ quasiparticle energies and GW+BSE excitonic spectra benchmarks:
//! 1. Bulk Silicon: PBE -> G0W0 gap opening + GW+BSE excitonic enhancement vs IPA.
//! 2. Bulk LiF: strong-exciton benchmark (large G0W0 gap opening and large exciton binding energy).
//! 3. 2D Monolayer h-BN: 2D slab Coulomb truncation (`CoulombTruncation::Slab2D`) in G0W0 + BSE.
//! 4. The exchange self-energy on its own vectors, and the slab head's mini-zone mean.

use crate::berry_support::{solve, solve_sized, Cell};
use mandacaru_math::C64;
use mandacaru_periodic::{
    bloch_mesh::MeshIndex,
    gw::{
        bands::{gw_band_structure, gw_dos},
        exchange_limit, g0w0, GwRequest,
    },
    optics::{
        bse::{operator, Request as BseRequest, Spin},
        dielectric::Kernel,
    },
    screening::interaction::{slab_head_average, CoulombTruncation},
};
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::PI;

const HA_TO_EV: f64 = 27.211_386_245_988;

fn diamond_si(mesh: [usize; 3]) -> Cell {
    let a = 10.26; // 5.43 A
    let h = 0.5 * a;
    Cell {
        library: "pbe-sr",
        symbols: vec!["Si", "Si"],
        lattice: Matrix3::new(0.0, h, h, h, 0.0, h, h, h, 0.0),
        grid: [12, 12, 12],
        fractional: vec![[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        moments: vec![0.0, 0.0],
        spin: false,
        spinor: false,
        functional: "pbe",
        mesh,
        hubbard: None,
        width: 1e-4,
    }
}

fn rocksalt_lif(mesh: [usize; 3]) -> Cell {
    let a = 7.62; // 4.03 A
    let h = 0.5 * a;
    Cell {
        library: "pbe-sr",
        symbols: vec!["Li", "F"],
        lattice: Matrix3::new(0.0, h, h, h, 0.0, h, h, h, 0.0),
        grid: [12, 12, 12],
        fractional: vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        moments: vec![0.0, 0.0],
        spin: false,
        spinor: false,
        functional: "pbe",
        mesh,
        hubbard: None,
        width: 1e-4,
    }
}

fn monolayer_hbn(mesh: [usize; 3]) -> Cell {
    let a = 4.73; // 2.50 A
    let c = 16.0;
    Cell {
        library: "pbe-sr",
        symbols: vec!["B", "N"],
        lattice: Matrix3::new(
            a,
            0.5 * a,
            0.0,
            0.0,
            0.5 * 3.0f64.sqrt() * a,
            0.0,
            0.0,
            0.0,
            c,
        ),
        grid: [10, 10, 20],
        fractional: vec![[1.0 / 3.0, 1.0 / 3.0, 0.5], [2.0 / 3.0, 2.0 / 3.0, 0.5]],
        moments: vec![0.0, 0.0],
        spin: false,
        spinor: false,
        functional: "pbe",
        mesh,
        hubbard: None,
        width: 1e-4,
    }
}

#[test]
fn bulk_si_g0w0_opens_gap_and_bse_enhances_absorption() {
    let solved = solve_sized(&diamond_si([2, 2, 2]), "raw", "SZ");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();

    let gw_req = GwRequest {
        cutoff: 1.8,
        bands: Some((4, 4)),
        ..GwRequest::default()
    };
    let gw = g0w0(&sampler, &mesh, &gw_req).unwrap();

    eprintln!(
        "Bulk Si (2x2x2 SZ): KS direct={:.3} eV, indirect={:.3} eV | G0W0 direct={:.3} eV, indirect={:.3} eV",
        gw.ks_direct_gap * HA_TO_EV,
        gw.ks_indirect_gap * HA_TO_EV,
        gw.qp_direct_gap * HA_TO_EV,
        gw.qp_indirect_gap * HA_TO_EV,
    );
    assert!(gw.qp_direct_gap > gw.ks_direct_gap);
    assert!(gw.qp_indirect_gap > gw.ks_indirect_gap);
    assert!(gw.states.iter().all(|s| s.z > 0.1 && s.z <= 1.0));
    assert!(gw.to_txt().contains("[G0W0 QUASIPARTICLE ENERGIES]"));
    assert!(gw.to_json().unwrap().contains("qp_direct_gap_ev"));

    // GW+BSE vs GW+IPA on the same QP eigenvalues.
    let mut bse_req = BseRequest::new(Kernel::Bse, Spin::Singlet);
    bse_req.cutoff = 1.8;
    bse_req.window = Some((4, 4));
    bse_req.qp_energies = Some(gw.qp_eigenvalues.clone());

    let mut ipa_req = BseRequest::new(Kernel::Independent, Spin::Singlet);
    ipa_req.cutoff = 1.8;
    ipa_req.window = Some((4, 4));
    ipa_req.qp_energies = Some(gw.qp_eigenvalues.clone());

    let op_bse = operator(&sampler, &mesh, &bse_req).unwrap();
    let ex_bse = op_bse.lowest(4, 1e-6, 100).unwrap();
    let summary = op_bse.analyze(&ex_bse);
    let eb_ev = summary.binding[0] * HA_TO_EV;
    eprintln!(
        "Bulk Si GW+BSE: lowest exciton={:.3} eV, binding E_b={:.3} eV, bright={:?}",
        ex_bse.energies[0] * HA_TO_EV,
        eb_ev,
        summary.is_bright(1e-3),
    );
    assert!(
        summary.binding[0] > 0.0,
        "Si BSE must yield positive binding energy"
    );

    // Compare GW+BSE vs GW+IPA peak absorption around the E1 edge.
    let op_ipa = operator(&sampler, &mesh, &ipa_req).unwrap();
    let ex_ipa = op_ipa.dense().unwrap();
    let ex_bse_full = op_bse.dense().unwrap();
    let z = C64::new(ex_bse.energies[0], 0.02);
    let eps2_bse = op_bse.tensor(&ex_bse_full, z)[0][0].im;
    let eps2_ipa = op_ipa.tensor(&ex_ipa, z)[0][0].im;
    eprintln!("Bulk Si at omega=E_0: eps2(BSE)={eps2_bse:.3} vs eps2(IPA)={eps2_ipa:.3}");
    assert!(
        eps2_bse > eps2_ipa,
        "BSE must enhance absorption at the excitonic edge"
    );
}

#[test]
fn bulk_lif_strong_exciton_g0w0_and_bse() {
    let solved = solve(&rocksalt_lif([2, 2, 2]));
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();

    let gw_req = GwRequest {
        cutoff: 1.8,
        bands: Some((3, 1)),
        ..GwRequest::default()
    };
    let gw = g0w0(&sampler, &mesh, &gw_req).unwrap();

    eprintln!(
        "Bulk LiF (2x2x2 SZ): KS gap={:.3} eV -> G0W0 gap={:.3} eV",
        gw.ks_direct_gap * HA_TO_EV,
        gw.qp_direct_gap * HA_TO_EV,
    );
    assert!(gw.qp_direct_gap > gw.ks_direct_gap);

    let mut bse_req = BseRequest::new(Kernel::Bse, Spin::Singlet);
    bse_req.cutoff = 1.8;
    bse_req.window = Some((3, 1));
    bse_req.qp_energies = Some(gw.qp_eigenvalues.clone());

    let op = operator(&sampler, &mesh, &bse_req).unwrap();
    let ex = op.lowest(4, 1e-6, 100).unwrap();
    let summary = op.analyze(&ex);
    let eb_ev = summary.binding[0] * HA_TO_EV;
    eprintln!(
        "Bulk LiF GW+BSE: lowest exciton={:.3} eV, binding E_b={:.3} eV",
        ex.energies[0] * HA_TO_EV,
        eb_ev
    );
    assert!(
        eb_ev > 0.5,
        "LiF must exhibit a strongly bound exciton: E_b={eb_ev} eV"
    );
}

#[test]
fn monolayer_hbn_2d_slab_truncation_g0w0_and_bse() {
    let solved = solve(&monolayer_hbn([2, 2, 1]));
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 2, 1], [0.; 3]).unwrap();
    let trunc = CoulombTruncation::Slab2D {
        axis: 2,
        thickness: 16.0,
    };

    let gw_req = GwRequest {
        cutoff: 1.5,
        bands: Some((2, 2)),
        truncation: trunc,
        ..GwRequest::default()
    };
    let gw = g0w0(&sampler, &mesh, &gw_req).unwrap();

    eprintln!(
        "2D h-BN (Slab2D): KS gap={:.3} eV -> G0W0 gap={:.3} eV",
        gw.ks_direct_gap * HA_TO_EV,
        gw.qp_direct_gap * HA_TO_EV,
    );
    assert!(gw.qp_direct_gap > gw.ks_direct_gap);

    let mut bse_req = BseRequest::new(Kernel::Bse, Spin::Singlet);
    bse_req.cutoff = 1.5;
    bse_req.window = Some((2, 2));
    bse_req.qp_energies = Some(gw.qp_eigenvalues);
    bse_req.truncation = trunc;

    let op = operator(&sampler, &mesh, &bse_req).unwrap();
    let ex = op.lowest(2, 1e-6, 100).unwrap();
    let summary = op.analyze(&ex);
    eprintln!(
        "2D h-BN GW+BSE (Slab2D): lowest exciton={:.3} eV, E_b={:.3} eV",
        ex.energies[0] * HA_TO_EV,
        summary.binding[0] * HA_TO_EV
    );
    assert!(summary.binding[0] > 0.0);
}

#[test]
fn bulk_si_g0w0_symmetry_equivalence_and_speedup() {
    let solved = solve_sized(&diamond_si([2, 2, 2]), "raw", "SZ");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();

    let req_sym = GwRequest {
        cutoff: 1.8,
        bands: Some((4, 4)),
        symmetry: true,
        ..GwRequest::default()
    };
    let gw_sym = g0w0(&sampler, &mesh, &req_sym).unwrap();

    let mut req_nosym = req_sym.clone();
    req_nosym.symmetry = false;
    let gw_nosym = g0w0(&sampler, &mesh, &req_nosym).unwrap();

    let mut max_diff_ev = 0.0f64;
    let mut max_gamma_diff_ev = 0.0f64;
    for (k, (row_s, row_n)) in gw_sym
        .qp_eigenvalues
        .iter()
        .zip(gw_nosym.qp_eigenvalues.iter())
        .enumerate()
    {
        for (&es, &en) in row_s.iter().zip(row_n.iter()) {
            let d = (es - en).abs() * HA_TO_EV;
            if k == 0 {
                max_gamma_diff_ev = max_gamma_diff_ev.max(d);
            }
            max_diff_ev = max_diff_ev.max(d);
        }
    }
    let speedup = gw_nosym.wall_time_s / gw_sym.wall_time_s.max(1e-6);
    eprintln!(
        "Bulk Si G0W0 symmetry: ibz_k={}/{}, ibz_q={}/{}, t_sym={:.3}s, t_nosym={:.3}s, speedup={:.2}x, max_gamma_diff={:.2e} eV, max_diff={:.2e} eV",
        gw_sym.ibz_kpoints,
        gw_sym.full_kpoints,
        gw_sym.ibz_qpoints,
        gw_sym.full_kpoints,
        gw_sym.wall_time_s,
        gw_nosym.wall_time_s,
        speedup,
        max_gamma_diff_ev,
        max_diff_ev,
    );
    assert!(gw_sym.symmetry);
    assert!(!gw_nosym.symmetry);
    assert!(gw_sym.ibz_kpoints < gw_sym.full_kpoints);
    assert!(gw_sym.ibz_qpoints < gw_sym.full_kpoints);
    assert!(
        max_gamma_diff_ev < 1e-4,
        "Symmetry ON vs OFF QP eigenvalues at Gamma must match: max_gamma_diff={max_gamma_diff_ev:.3e} eV"
    );
    assert!(
        max_diff_ev < 0.05,
        "Symmetry ON vs OFF QP eigenvalues across BZ must agree within mini-zone anisotropy: max_diff={max_diff_ev:.3e} eV"
    );
}

#[test]
fn bulk_si_gw_band_structure_and_pdos() {
    let solved = solve_sized(&diamond_si([2, 1, 1]), "raw", "SZ");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();

    let gw_req = GwRequest {
        cutoff: 1.5,
        bands: Some((2, 2)),
        ..GwRequest::default()
    };
    let gw = g0w0(&sampler, &mesh, &gw_req).unwrap();

    // High-symmetry path: Gamma -> X -> L -> Gamma
    let waypoints = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 0.0],
    ];
    let mut k_path = Vec::new();
    let steps = 3usize;
    for seg in waypoints.windows(2) {
        for i in 0..steps {
            let t = i as f64 / steps as f64;
            k_path.push([
                seg[0][0] * (1.0 - t) + seg[1][0] * t,
                seg[0][1] * (1.0 - t) + seg[1][1] * t,
                seg[0][2] * (1.0 - t) + seg[1][2] * t,
            ]);
        }
    }
    k_path.push(waypoints[waypoints.len() - 1]);

    let bands = gw_band_structure(&sampler, &mesh, &gw, &k_path).unwrap();
    eprintln!(
        "Bulk Si GW Band Structure: direct_gap={:.3} eV, indirect_gap={:.3} eV",
        bands.direct_gap_ha * HA_TO_EV,
        bands.indirect_gap_ha * HA_TO_EV,
    );
    assert!(bands.indirect_gap_ha > 0.0);
    assert!(bands.direct_gap_ha >= bands.indirect_gap_ha - 1e-6);
    assert!(bands.to_csv().contains("e_ks_ev,e_qp_ev"));
    assert!(bands.to_json().unwrap().contains("qp_eigenvalues_ev"));
    assert!(bands.to_txt().contains("[GW BAND STRUCTURE]"));

    let n_e = 121usize;
    let e_min = bands.vbm_ha - 0.3;
    let e_max = bands.cbm_ha + 0.3;
    let energies: Vec<f64> = (0..n_e)
        .map(|i| e_min + (e_max - e_min) * (i as f64) / ((n_e - 1) as f64))
        .collect();
    let dos = gw_dos(&sampler, &mesh, &gw, &energies, 0.004).unwrap();
    let mid_gap = 0.5 * (bands.vbm_ha + bands.cbm_ha);
    let mid_idx = energies
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - mid_gap).abs().total_cmp(&(b.1 - mid_gap).abs()))
        .map(|(i, _)| i)
        .unwrap();
    let max_val_dos = dos.total_dos.iter().copied().fold(0.0f64, f64::max);
    eprintln!(
        "Bulk Si GW DOS: max_dos={max_val_dos:.3}, mid_gap_dos={:.3e}",
        dos.total_dos[mid_idx]
    );
    assert!(max_val_dos > 0.0);
    assert!(dos.total_dos[mid_idx] < 0.05 * max_val_dos);
    assert!(dos.pdos.iter().any(|&v| v > 0.0));
    assert!(dos.to_csv().contains("energy_ev,total_dos"));
    assert!(dos.to_json().unwrap().contains("\"pdos\""));
}

#[test]
fn spin_polarized_g0w0_resolves_up_and_down_channels() {
    // Triplet O2 molecule in a cubic supercell (collinear spin-polarized).
    let l = 10.0;
    let o2 = Cell {
        library: "pbe-sr",
        symbols: vec!["O", "O"],
        lattice: Matrix3::new(l, 0.0, 0.0, 0.0, l, 0.0, 0.0, 0.0, l),
        grid: [14, 14, 14],
        fractional: vec![[0.5, 0.5, 0.386], [0.5, 0.5, 0.614]],
        moments: vec![1.0, 1.0],
        spin: true,
        spinor: false,
        functional: "pbe",
        mesh: [1, 1, 1],
        hubbard: None,
        width: 1e-4,
    };
    let solved = solve(&o2);
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();

    let gw_req = GwRequest {
        cutoff: 1.6,
        bands: Some((3, 3)),
        ..GwRequest::default()
    };
    let gw = g0w0(&sampler, &mesh, &gw_req).unwrap();

    let up_states: Vec<_> = gw.states.iter().filter(|s| s.spin == 0).collect();
    let dn_states: Vec<_> = gw.states.iter().filter(|s| s.spin == 1).collect();
    assert!(!up_states.is_empty() && !dn_states.is_empty());

    let max_spin_split_ev = up_states
        .iter()
        .zip(dn_states.iter())
        .map(|(u, d)| (u.e_qp - d.e_qp).abs() * HA_TO_EV)
        .fold(0.0f64, f64::max);
    eprintln!(
        "Triplet O2 spin-polarized G0W0: KS gap={:.3} eV -> QP gap={:.3} eV, max_spin_split={:.3} eV",
        gw.ks_direct_gap * HA_TO_EV,
        gw.qp_direct_gap * HA_TO_EV,
        max_spin_split_ev
    );
    assert!(gw.qp_direct_gap > gw.ks_direct_gap);
    assert!(
        max_spin_split_ev > 0.1,
        "Spin-polarized G0W0 must resolve spin-up and spin-down QP energies"
    );
}

#[test]
fn mos2_soc_g0w0_band_gap_and_vb_splitting() {
    // 1H-MoS2 monolayer (a = 3.16 A = 5.97 Bohr, c = 16 Bohr, S-S = 3.13 A = 5.91 Bohr).
    let a = 5.97;
    let c = 16.0;
    let dz = 2.955 / c;
    let mos2 = Cell {
        library: "pbe-fr",
        symbols: vec!["Mo", "S", "S"],
        lattice: Matrix3::new(
            a,
            0.5 * a,
            0.0,
            0.0,
            0.5 * 3.0f64.sqrt() * a,
            0.0,
            0.0,
            0.0,
            c,
        ),
        grid: [10, 10, 20],
        fractional: vec![
            [1.0 / 3.0, 1.0 / 3.0, 0.5],
            [2.0 / 3.0, 2.0 / 3.0, 0.5 - dz],
            [2.0 / 3.0, 2.0 / 3.0, 0.5 + dz],
        ],
        moments: vec![0.0, 0.0, 0.0],
        spin: false,
        spinor: true,
        functional: "pbe",
        mesh: [3, 3, 1],
        hubbard: None,
        width: 1e-4,
    };
    let solved = solve_sized(&mos2, "raw", "SZ");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([3, 3, 1], [0.; 3]).unwrap();

    let n_occ = solved.state.occupations[0]
        .iter()
        .filter(|&&f| f > 0.5)
        .count();
    let mut gw_req = GwRequest {
        cutoff: 1.5,
        bands: Some((4.min(n_occ), 4)),
        ..GwRequest::default()
    };
    gw_req.truncation = CoulombTruncation::Slab2D {
        axis: 2,
        thickness: c,
    };
    let gw = g0w0(&sampler, &mesh, &gw_req).unwrap();

    // Locate K = (1/3, 2/3, 0) in the 60-degree hexagonal basis on the 3x3x1 mesh.
    let k_idx = (0..mesh.points())
        .find(|&k| {
            let f = mesh.fractional(mesh.indices(k));
            (f[0] - 1.0 / 3.0).abs() < 1e-6 && (f[1] - 2.0 / 3.0).abs() < 1e-6
        })
        .unwrap();
    let delta_so_ev =
        (gw.qp_eigenvalues[k_idx][n_occ - 1] - gw.qp_eigenvalues[k_idx][n_occ - 2]) * HA_TO_EV;
    eprintln!(
        "1H-MoS2 SOC G0W0 (Slab2D): KS direct gap={:.3} eV -> QP direct gap={:.3} eV, Delta_SO_VB(K)={:.3} eV",
        gw.ks_direct_gap * HA_TO_EV,
        gw.qp_direct_gap * HA_TO_EV,
        delta_so_ev
    );
    assert!(gw.qp_direct_gap > gw.ks_direct_gap);
    assert!(
        delta_so_ev > 0.05,
        "1H-MoS2 SOC G0W0 must resolve valence-band spin-orbit splitting at K: Delta_SO={delta_so_ev:.3} eV"
    );
}

#[test]
fn bulk_si_bse_symmetry_equivalence_and_speedup() {
    let solved = solve_sized(&diamond_si([2, 2, 2]), "raw", "SZ");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();

    let mut req_sym = BseRequest::new(Kernel::Bse, Spin::Singlet);
    req_sym.cutoff = 1.8;
    req_sym.window = Some((4, 4));
    req_sym.symmetry = true;
    let op_sym = operator(&sampler, &mesh, &req_sym).unwrap();
    let ex_sym = op_sym.lowest(6, 1e-6, 100).unwrap();
    let summary_sym = op_sym.analyze(&ex_sym);

    let mut req_nosym = req_sym.clone();
    req_nosym.symmetry = false;
    let op_nosym = operator(&sampler, &mesh, &req_nosym).unwrap();
    let ex_nosym = op_nosym.lowest(6, 1e-6, 100).unwrap();

    let max_exc_diff_ev = ex_sym
        .energies
        .iter()
        .zip(ex_nosym.energies.iter())
        .map(|(a, b)| (a - b).abs() * HA_TO_EV)
        .fold(0.0f64, f64::max);

    let z = C64::new(ex_sym.energies[0], 0.02);
    let eps_sym = op_sym.tensor(&ex_sym, z);
    let eps_nosym = op_nosym.tensor(&ex_nosym, z);
    let eps_diff = (0..3)
        .flat_map(|a| (0..3).map(move |b| (eps_sym[a][b] - eps_nosym[a][b]).norm()))
        .fold(0.0f64, f64::max);
    let speedup = op_nosym.wall_time_s / op_sym.wall_time_s.max(1e-6);
    eprintln!(
        "Bulk Si BSE symmetry: ibz_q={}/{}, t_sym={:.3}s, t_nosym={:.3}s, speedup={speedup:.2}x, max_exc_diff={max_exc_diff_ev:.2e} eV, eps_diff={eps_diff:.2e}",
        op_sym.ibz_qpoints,
        mesh.points(),
        op_sym.wall_time_s,
        op_nosym.wall_time_s,
    );
    assert!(op_sym.symmetry && !op_nosym.symmetry);
    assert!(op_sym.ibz_qpoints < mesh.points());
    assert!(
        max_exc_diff_ev < 0.05,
        "BSE symmetry ON vs OFF exciton energies must match: max_diff={max_exc_diff_ev:.3e} eV"
    );
    assert!(op_sym
        .to_txt(&ex_sym, &summary_sym)
        .contains("[BSE EXCITONS]"));
}

#[test]
fn bulk_si_spin_polarized_matches_singlet_and_triplet() {
    let si_unpol = diamond_si([2, 2, 2]);
    let solved_unpol = solve_sized(&si_unpol, "raw", "SZ");
    let sampler_unpol = solved_unpol.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();

    let mut req_s = BseRequest::new(Kernel::Bse, Spin::Singlet);
    req_s.cutoff = 1.5;
    req_s.window = Some((4, 4));
    let op_s = operator(&sampler_unpol, &mesh, &req_s).unwrap();
    let ex_s = op_s.lowest(4, 1e-6, 100).unwrap();

    let mut req_t = req_s.clone();
    req_t.spin = Spin::Triplet;
    let op_t = operator(&sampler_unpol, &mesh, &req_t).unwrap();
    let ex_t = op_t.lowest(4, 1e-6, 100).unwrap();

    let mut si_pol = diamond_si([2, 2, 2]);
    si_pol.spin = true;
    let solved_pol = solve_sized(&si_pol, "raw", "SZ");
    let sampler_pol = solved_pol.sampler();
    let mut req_pol = BseRequest::new(Kernel::Bse, Spin::Singlet);
    req_pol.cutoff = 1.5;
    req_pol.window = Some((4, 4));
    let op_pol = operator(&sampler_pol, &mesh, &req_pol).unwrap();
    let ex_pol = op_pol.lowest(8, 1e-6, 100).unwrap();

    // Spin-polarized lowest exciton must match spin-unpolarized triplet E_0; singlet E_0 must appear in ex_pol.
    let e0_t_ev = ex_t.energies[0] * HA_TO_EV;
    let e0_s_ev = ex_s.energies[0] * HA_TO_EV;
    let e0_pol_ev = ex_pol.energies[0] * HA_TO_EV;
    let singlet_match_err = ex_pol
        .energies
        .iter()
        .map(|&e| (e * HA_TO_EV - e0_s_ev).abs())
        .fold(f64::INFINITY, f64::min);
    eprintln!(
        "Bulk Si spin-polarized vs singlet/triplet: E0(triplet)={e0_t_ev:.4} eV, E0(singlet)={e0_s_ev:.4} eV, E0(spin-pol)={e0_pol_ev:.4} eV, singlet_match_err={singlet_match_err:.2e} eV"
    );
    assert!((e0_pol_ev - e0_t_ev).abs() < 1e-3);
    assert!(singlet_match_err < 1e-3);
}

#[test]
fn triplet_o2_spin_polarized_g0w0_and_bse() {
    let l = 10.0;
    let o2 = Cell {
        library: "pbe-sr",
        symbols: vec!["O", "O"],
        lattice: Matrix3::new(l, 0.0, 0.0, 0.0, l, 0.0, 0.0, 0.0, l),
        grid: [14, 14, 14],
        fractional: vec![[0.5, 0.5, 0.386], [0.5, 0.5, 0.614]],
        moments: vec![1.0, 1.0],
        spin: true,
        spinor: false,
        functional: "pbe",
        mesh: [1, 1, 1],
        hubbard: None,
        width: 1e-4,
    };
    let solved = solve_sized(&o2, "raw", "DZ");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();

    let gw_req = GwRequest {
        cutoff: 1.6,
        bands: None,
        ..GwRequest::default()
    };
    let gw = g0w0(&sampler, &mesh, &gw_req).unwrap();

    let mut bse_req = BseRequest::new(Kernel::Bse, Spin::Singlet);
    bse_req.cutoff = 1.6;
    bse_req.window = None;
    bse_req.qp_energies = Some(gw.qp_eigenvalues);
    let op = operator(&sampler, &mesh, &bse_req).unwrap();
    let ex = op.lowest(4, 1e-6, 100).unwrap();
    let summary = op.analyze(&ex);
    let eb_ev = summary.binding[0] * HA_TO_EV;
    eprintln!(
        "Triplet O2 spin-polarized GW+BSE: lowest exciton={:.3} eV, E_b={eb_ev:.3} eV, dom_spin={}",
        ex.energies[0] * HA_TO_EV,
        summary.dominant_channels[0]
    );
    assert!(eb_ev > 0.5);
    assert!(op.to_txt(&ex, &summary).contains("[BSE EXCITONS]"));
}

#[test]
fn mos2_soc_g0w0_and_bse_a_b_excitons() {
    let a = 5.97;
    let c = 16.0;
    let dz = 2.955 / c;
    let mos2 = Cell {
        library: "pbe-fr",
        symbols: vec!["Mo", "S", "S"],
        lattice: Matrix3::new(
            a,
            0.5 * a,
            0.0,
            0.0,
            0.5 * 3.0f64.sqrt() * a,
            0.0,
            0.0,
            0.0,
            c,
        ),
        grid: [10, 10, 20],
        fractional: vec![
            [1.0 / 3.0, 1.0 / 3.0, 0.5],
            [2.0 / 3.0, 2.0 / 3.0, 0.5 - dz],
            [2.0 / 3.0, 2.0 / 3.0, 0.5 + dz],
        ],
        moments: vec![0.0, 0.0, 0.0],
        spin: false,
        spinor: true,
        functional: "pbe",
        mesh: [3, 3, 1],
        hubbard: None,
        width: 1e-4,
    };
    let solved = solve_sized(&mos2, "raw", "SZ");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([3, 3, 1], [0.; 3]).unwrap();
    let n_occ = solved.state.occupations[0]
        .iter()
        .filter(|&&f| f > 0.5)
        .count();

    let trunc = CoulombTruncation::Slab2D {
        axis: 2,
        thickness: c,
    };
    let gw_req = GwRequest {
        cutoff: 1.5,
        bands: Some((4.min(n_occ), 4)),
        truncation: trunc,
        ..GwRequest::default()
    };
    let gw = g0w0(&sampler, &mesh, &gw_req).unwrap();

    let mut bse_req = BseRequest::new(Kernel::Bse, Spin::Singlet);
    bse_req.cutoff = 1.5;
    bse_req.window = Some((4.min(n_occ), 4));
    bse_req.qp_energies = Some(gw.qp_eigenvalues);
    bse_req.truncation = trunc;
    let op = operator(&sampler, &mesh, &bse_req).unwrap();
    let ex = op.lowest(12, 1e-6, 100).unwrap();
    let summary = op.analyze(&ex);
    let bright = summary.is_bright(1e-3);
    let eb_ev = summary.binding[0] * HA_TO_EV;
    let bright_energies: Vec<f64> = ex
        .energies
        .iter()
        .zip(&bright)
        .filter_map(|(&e, &is_b)| if is_b { Some(e * HA_TO_EV) } else { None })
        .collect();
    eprintln!(
        "1H-MoS2 SOC GW+BSE (Slab2D): E0={:.3} eV, E_b={eb_ev:.3} eV, bright_excitons={bright_energies:.3?}",
        ex.energies[0] * HA_TO_EV,
    );
    assert!(
        eb_ev > 0.2,
        "MoS2 must exhibit a bound exciton: E_b={eb_ev} eV"
    );
    assert!(
        !bright_energies.is_empty(),
        "MoS2 must have bright excitons"
    );
    assert!(op.to_txt(&ex, &summary).contains("[BSE EXCITONS]"));
}

/// `Sigma_x` runs over its own vectors, by default the largest sphere the density grid resolves,
/// against the `V_xc` of that grid. Every term `|M|^2 v` is positive, so each state's `Sigma_x`
/// falls as the vectors are added, and it reaches a plateau: the last quarter of the radius moves
/// it by a small part of what the vectors past the response cutoff do. With the response cutoff
/// it is the `Sigma_x` of the response vectors (the only one until 2026-12-14). Measured
/// 2026-12-14 (Si 2 x 2 x 2 SZ): the largest shift past 1.8 Bohr^-1 is -0.880 eV, 3.4 Bohr^-1 to
/// the grid's sphere -0.003 eV; the gaps 3.5946 / 2.7674 eV became 3.6035 / 2.7935 eV.
#[test]
fn the_exchange_self_energy_converges_on_its_own_vectors() {
    // The Gamma-only mesh, a 10-point grid (fewer vectors in the grid's sphere) and the two bands
    // at the gap keep the three runs short; the plateau of Sigma_x past the response cutoff is
    // the same statement.
    let mut cell = diamond_si([1, 1, 1]);
    cell.grid = [10, 10, 10];
    let solved = solve_sized(&cell, "raw", "SZ");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let limit = exchange_limit(&sampler, &mesh);
    let run = |exchange_cutoff: Option<f64>| {
        let request = GwRequest {
            cutoff: 1.2,
            bands: Some((1, 1)),
            exchange_cutoff,
            ..GwRequest::default()
        };
        g0w0(&sampler, &mesh, &request).unwrap()
    };
    let response = run(Some(1.2));
    let inner = run(Some(0.85 * limit));
    let full = run(None);
    assert_eq!(full.exchange_cutoff, limit);
    assert!(full.to_txt().contains("exchange_cutoff_bohr-1"));
    let (mut past_response, mut past_inner) = (0f64, 0f64);
    for ((r, i), f) in response.states.iter().zip(&inner.states).zip(&full.states) {
        assert!(f.sigma_x <= i.sigma_x + 1e-12 && i.sigma_x <= r.sigma_x + 1e-12);
        past_response = past_response.max(r.sigma_x - f.sigma_x);
        past_inner = past_inner.max(i.sigma_x - f.sigma_x);
    }
    eprintln!(
        "Si Sigma_x: grid sphere {limit:.3} Bohr^-1; largest shift past 1.2 Bohr^-1 {:.4} eV, \
         past {:.3} Bohr^-1 {:.4} eV; gaps {:.4} / {:.4} eV at the response cutoff, {:.4} / {:.4} eV",
        -past_response * HA_TO_EV,
        0.85 * limit,
        -past_inner * HA_TO_EV,
        response.qp_direct_gap * HA_TO_EV,
        response.qp_indirect_gap * HA_TO_EV,
        full.qp_direct_gap * HA_TO_EV,
        full.qp_indirect_gap * HA_TO_EV,
    );
    assert!(past_response > 1e-3, "{past_response:e}");
    assert!(past_inner < 0.1 * past_response, "{past_inner:e}");
    let beyond = GwRequest {
        exchange_cutoff: Some(1.01 * limit),
        ..GwRequest::default()
    };
    let refused = g0w0(&sampler, &mesh, &beyond);
    assert!(refused.is_err_and(|e| e.to_string().contains("exchange_cutoff")));
}

/// The slab head is the in-plane mini-zone mean of `4 pi / q^2 (1 - exp(-q L / 2))`, which
/// diverges as `2 pi L / q` (the point value at `q = 0` was zero, which dropped the term). For
/// `q L << 1` on a square zone of side `s` the mean is `2 pi L 4 ln(1 + sqrt 2) / s - pi L^2 / 2`
/// (the mean of `1 / q` over the square is `4 ln(1 + sqrt 2) / s`). A sheet's screening lowers it
/// and the unscreened tensor leaves it; a mesh sampled out of the plane is refused.
#[test]
fn the_slab_head_is_the_mini_zone_mean_of_the_two_dimensional_kernel() {
    let (a, n, c) = (6.0, 4usize, 30.0);
    let reciprocal = Matrix3::from_diagonal(&Vector3::new(2. * PI / a, 2. * PI / a, 2. * PI / c));
    let mesh = MeshIndex::new([n, n, 1], [0.; 3]).unwrap();
    let side = 2. * PI / a / n as f64;
    let thin = 1e-3 / side;
    let (screened, bare) =
        slab_head_average(&reciprocal, &mesh, 2, thin, &Matrix3::identity(), 24).unwrap();
    let expected = 2. * PI * thin * 4. * (1. + 2f64.sqrt()).ln() / side - 0.5 * PI * thin * thin;
    eprintln!("slab head, q L << 1: {bare:.12e} against {expected:.12e}");
    assert_eq!(screened, bare);
    assert!(
        (bare - expected).abs() < 1e-7 * expected,
        "{bare:e} {expected:e}"
    );

    let sheet = Matrix3::from_diagonal(&Vector3::new(1.5, 1.5, 1.1));
    let (screened, bare) = slab_head_average(&reciprocal, &mesh, 2, c, &sheet, 24).unwrap();
    eprintln!("slab head, L = {c}: screened {screened:.6e}, bare {bare:.6e}");
    assert!(screened > 0. && screened < bare);

    let sampled = MeshIndex::new([n, n, 2], [0.; 3]).unwrap();
    assert!(slab_head_average(&reciprocal, &sampled, 2, c, &sheet, 24).is_err());
}

/// The slab head in float32 (`slab_head_average::<f32>`, reciprocal vectors, thickness and
/// tensor rounded once from float64) follows the float64 one: the mini-zone mean of the screened
/// and the bare kernel agree to float32 roundoff, and the screening still lowers the head.
#[test]
fn the_float32_slab_head_follows_the_float64_one() {
    let (a, n, c) = (6.0, 4usize, 30.0);
    let reciprocal = Matrix3::from_diagonal(&Vector3::new(2. * PI / a, 2. * PI / a, 2. * PI / c));
    let mesh = MeshIndex::new([n, n, 1], [0.; 3]).unwrap();
    let sheet = Matrix3::from_diagonal(&Vector3::new(1.5, 1.5, 1.1));
    let (screened, bare) = slab_head_average(&reciprocal, &mesh, 2, c, &sheet, 24).unwrap();
    let (low_screened, low_bare): (f32, f32) = slab_head_average(
        &reciprocal.map(|x| x as f32),
        &mesh,
        2,
        c as f32,
        &sheet.map(|x| x as f32),
        24,
    )
    .unwrap();
    let (s, b) = (
        (low_screened as f64 - screened).abs() / screened,
        (low_bare as f64 - bare).abs() / bare,
    );
    eprintln!("slab head float32 against float64: screened {s:.2e}, bare {b:.2e} (relative)");
    assert!(s < 1e-5 && b < 1e-5, "{s:e} {b:e}");
    assert!(low_screened > 0. && low_screened < low_bare);
}

/// The sphere terms of $\Sigma_x$ and $V_{xc}$ (one-center exchange, core-valence exchange and the
/// dataset's one-center exchange-correlation): LiF at DZP on a 2x2x2 mesh opens its gap from the
/// PBE 8.7 eV to experiment's 14.2 eV, where the plane-wave remainder of the spheres left 17.3 eV.
#[test]
fn lif_quasiparticle_gap_meets_experiment_with_the_sphere_terms() {
    let cell = rocksalt_lif([2, 2, 2]);
    let solved = solve_sized(&cell, "raw", "DZP");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();
    let request = GwRequest {
        cutoff: 1.8,
        bands: Some((2, 2)),
        ..GwRequest::default()
    };
    let gw = g0w0(&sampler, &mesh, &request).unwrap();
    let (ks, qp) = (gw.ks_direct_gap * HA_TO_EV, gw.qp_direct_gap * HA_TO_EV);
    assert!(
        (13.0..15.5).contains(&qp) && qp > ks + 3.0,
        "LiF G0W0 gap {qp:.3} eV from KS {ks:.3} eV (experiment 14.2)"
    );
}
