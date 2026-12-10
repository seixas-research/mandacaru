//! Fast (< 30 s) crystal DFT+U optics, BSE, and real-time TDDFT gates (`DFTU_CRPA_PLAN.md` F4-2):
//!
//! - `hubbard_velocity` (`i [V_U, r]`) Hermiticity and gauge derivative against `phased_projections`;
//! - `hubbard_second_moment` (`-[r_a, [r_b, V_U]]`) Hermiticity, symmetry, and second derivative
//!   against `phased_projections`, plus the TRK diamagnetic correction `hubbard_diamagnetic_correction`;
//! - Crystal `dielectric` (`Independent`, `Hartree`) and `bse` (`Bse`, `Singlet`) with DFT+U
//!   (collinear and spinor);
//! - Crystal `realtime` with DFT+U (`adiabatic`, `hartree`, `moved`) and spinor crystal `realtime`
//!   (with and without `+U`): norm conservation, bounded energy drift, and finite current.
//!
//! Needs `MANDACARU_PAW_PATH`.
use crate::berry_support;

use berry_support::*;
use mandacaru_math::C64;
use mandacaru_models::realtime::Kernel as RtKernel;
use mandacaru_periodic::{
    bloch_mesh::MeshIndex,
    optics::{
        bse,
        dielectric::{dielectric, Kernel as OptKernel, Request as OptRequest},
        momentum::{
            hubbard_diamagnetic_correction, hubbard_operator, hubbard_second_moment,
            hubbard_velocity,
        },
        realtime::{propagate, Formulation, Request as RtRequest},
    },
    setup::spheres::phased_projections,
};
use nalgebra::{DMatrix, Matrix3, Vector3};

type Matrix = DMatrix<C64>;

/// CuH in a small cubic cell (12 valence electrons, closed-shell insulator with Cu 3d for DFT+U),
/// Gamma-only SZ basis: fast (< 2 s SCF) for both collinear (`lda-sr`) and spinor (`lda-fr`).
fn cuh_cell(library: &'static str, spinor: bool, hubbard: Option<&'static str>) -> Cell {
    Cell {
        library,
        symbols: vec!["Cu", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(7.5, 7.5, 7.5)),
        grid: [14, 14, 14],
        fractional: vec![[0.25, 0.5, 0.5], [0.25 + 2.76 / 7.5, 0.5, 0.5]],
        moments: vec![0., 0.],
        spin: false,
        spinor,
        functional: "lda",
        mesh: [1, 1, 1],
        hubbard,
        width: 1e-3,
    }
}

const CU_HUBBARD: &str = r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5}}"#;

/// `exp(-i A.r) V_U exp(i A.r)` in the Bloch LCAO basis at `k` from `phased_projections`.
fn phased_hubbard(
    solved: &Solved,
    k: [f64; 3],
    field: [f64; 3],
    operator: &Matrix,
    spinor: bool,
) -> Matrix {
    let setup = &solved.setup;
    let m = setup.shells.functions();
    let p = setup.projectors.len();
    let buf = phased_projections(
        &solved.ctx,
        &setup.shells,
        &setup.lattice,
        &[k],
        &setup.projectors,
        field,
    )
    .unwrap();
    let pa = Matrix::from_row_slice(m, p, buf.as_slice());
    let pa_adj = pa.adjoint();
    if !spinor {
        &pa * operator * &pa_adj
    } else {
        let mut out = Matrix::zeros(2 * m, 2 * m);
        for s in 0..2 {
            for t in 0..2 {
                let op_st = operator.view((s * p, t * p), (p, p));
                out.view_mut((s * m, t * m), (m, m))
                    .copy_from(&(&pa * op_st * &pa_adj));
            }
        }
        out
    }
}

#[test]
fn hubbard_velocity_and_second_moment_match_phased_finite_differences_and_trk() {
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    for (label, library, spinor) in [("collinear", "lda-sr", false), ("spinor", "lda-fr", true)] {
        let solved = solve(&cuh_cell(library, spinor, Some(CU_HUBBARD)));
        let sampler = solved.sampler();
        let (op, is_spinor) = hubbard_operator(&solved.crystal, &solved.state, 0).unwrap();
        assert_eq!(is_spinor, spinor);
        let k = [0.1, -0.05, 0.08];
        let vel = hubbard_velocity(&solved.ctx, &solved.setup, k, op, spinor).unwrap();
        let sec = hubbard_second_moment(&solved.ctx, &solved.setup, k, op, spinor).unwrap();

        let h = 1e-3;
        let v0 = phased_hubbard(&solved, k, [0.; 3], op, spinor);
        let mut vel_miss = 0f64;
        let mut vel_scale = 0f64;
        let mut sec_miss = 0f64;
        let mut sec_scale = 0f64;
        for a in 0..3 {
            let herm_v = (&vel[a] - vel[a].adjoint()).norm();
            assert!(
                herm_v < 1e-12,
                "{label} axis {a}: non-Hermitian velocity {herm_v:e}"
            );
            let mut ea = [0.; 3];
            ea[a] = h;
            let vp = phased_hubbard(&solved, k, ea, op, spinor);
            let vm = phased_hubbard(&solved, k, ea.map(|x| -x), op, spinor);
            let fd_vel = (&vp - &vm) * C64::new(0.5 / h, 0.);
            vel_scale = vel_scale.max(vel[a].norm());
            vel_miss = vel_miss.max((&vel[a] - &fd_vel).norm());

            let herm_s = (&sec[a][a] - sec[a][a].adjoint()).norm();
            assert!(
                herm_s < 1e-12,
                "{label} axis {a}: non-Hermitian second moment {herm_s:e}"
            );
            let fd_sec = (&vp + &vm - &v0 * C64::new(2., 0.)) * C64::new(1. / (h * h), 0.);
            sec_scale = sec_scale.max(sec[a][a].norm());
            sec_miss = sec_miss.max((&sec[a][a] - &fd_sec).norm());

            for b in (a + 1)..3 {
                assert!(
                    (&sec[a][b] - &sec[b][a]).norm() < 1e-12,
                    "{label} ({a},{b}): asymmetric second moment"
                );
                let herm_ab = (&sec[a][b] - sec[a][b].adjoint()).norm();
                assert!(
                    herm_ab < 1e-12,
                    "{label} ({a},{b}): non-Hermitian {herm_ab:e}"
                );
                let mut pp = [0.; 3];
                let mut pm = [0.; 3];
                let mut mp = [0.; 3];
                let mut mm = [0.; 3];
                pp[a] = h;
                pp[b] = h;
                pm[a] = h;
                pm[b] = -h;
                mp[a] = -h;
                mp[b] = h;
                mm[a] = -h;
                mm[b] = -h;
                let fd_ab = (phased_hubbard(&solved, k, pp, op, spinor)
                    - phased_hubbard(&solved, k, pm, op, spinor)
                    - phased_hubbard(&solved, k, mp, op, spinor)
                    + phased_hubbard(&solved, k, mm, op, spinor))
                    * C64::new(0.25 / (h * h), 0.);
                sec_scale = sec_scale.max(sec[a][b].norm());
                sec_miss = sec_miss.max((&sec[a][b] - &fd_ab).norm());
            }
        }
        let delta_n = hubbard_diamagnetic_correction(&sampler, &mesh).unwrap();
        let trk_trace = delta_n[0][0] + delta_n[1][1] + delta_n[2][2];
        eprintln!(
            "CuH {label} +U: vel miss {vel_miss:.2e}/{vel_scale:.2e}, sec miss {sec_miss:.2e}/{sec_scale:.2e}, TRK Delta N_U trace {trk_trace:+.4e}"
        );
        assert!(vel_scale > 1e-5 && vel_miss < 1e-5 * vel_scale);
        assert!(sec_scale > 1e-5 && sec_miss < 1e-5 * sec_scale);
        assert!(trk_trace.is_finite() && trk_trace.abs() > 1e-6);
        for a in 0..3 {
            for b in 0..3 {
                assert!((delta_n[a][b] - delta_n[b][a]).abs() < 1e-11);
            }
        }
    }
}

#[test]
fn crystal_dielectric_and_bse_with_hubbard_u_collinear_and_spinor() {
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let freqs = vec![0.05, 0.15, 0.30];
    for (label, library, spinor) in [("collinear", "lda-sr", false), ("spinor", "lda-fr", true)] {
        let solved = solve(&cuh_cell(library, spinor, Some(CU_HUBBARD)));
        let sampler = solved.sampler();
        for kernel in [OptKernel::Independent, OptKernel::Hartree] {
            let mut req = OptRequest::new(freqs.clone(), 0.05, kernel);
            req.cutoff = 1.5;
            let eps = dielectric(&sampler, &mesh, &req).unwrap();
            let iso_static =
                (eps.static_tensor[0][0] + eps.static_tensor[1][1] + eps.static_tensor[2][2]) / 3.;
            let sum_trace = eps.sum_rule[0][0] + eps.sum_rule[1][1] + eps.sum_rule[2][2];
            eprintln!(
                "CuH {label} +U {}: eps_iso(0)={iso_static:.4}, sum_rule_tr={sum_trace:.4}, residual={:.2e}",
                kernel.name(),
                eps.residual
            );
            assert!(iso_static.is_finite() && iso_static > 1.0);
            assert!(sum_trace.is_finite() && sum_trace > 0.0);
            for t in &eps.tensor {
                for a in 0..3 {
                    assert!(t[a][a].re.is_finite() && t[a][a].im >= -1e-12);
                }
            }
        }
        let mut bse_req = bse::Request::new(OptKernel::Bse, bse::Spin::Singlet);
        bse_req.cutoff = 1.5;
        // A spinor crystal's bands are Kramers pairs: `(2, 1)` would keep one band of the lowest
        // conduction pair, which is refused by name, so it keeps the pair.
        bse_req.window = Some(if spinor { (2, 2) } else { (2, 1) });
        bse_req.scissor = 0.25;
        let op = bse::operator(&sampler, &mesh, &bse_req).unwrap();
        let ex = op.lowest(2, 1e-8, 200).unwrap();
        eprintln!(
            "CuH {label} +U BSE: hermiticity={:.2e}, onset={:.4}, E0={:.4}",
            op.hermiticity, op.onset, ex.energies[0]
        );
        assert!(op.hermiticity < 1e-10);
        assert!(
            ex.converged
                && ex.energies[0].is_finite()
                && ex.energies[0] > 0.0
                && ex.energies[0] < op.onset
        );
    }
}

#[test]
fn crystal_realtime_with_hubbard_u_and_spinor_conserves_norm_and_energy() {
    // Collinear CuH +U: adiabatic (fixed), hartree (fixed), and moved (adiabatic).
    let col = solve(&cuh_cell("lda-sr", false, Some(CU_HUBBARD)));
    let col_sampler = col.sampler();
    for (label, kernel, formulation) in [
        (
            "collinear +U adiabatic",
            RtKernel::Adiabatic,
            Formulation::Fixed,
        ),
        (
            "collinear +U hartree",
            RtKernel::Hartree,
            Formulation::Fixed,
        ),
        (
            "collinear +U moved",
            RtKernel::Adiabatic,
            Formulation::Moved,
        ),
    ] {
        let mut req = RtRequest::new([1., 0., 0.], 1e-3, 0.08, 12);
        req.kernel = kernel;
        req.formulation = formulation;
        let run = propagate(&col_sampler, &req).unwrap();
        let peak = run.along.iter().fold(0f64, |m, v| m.max(v.abs()));
        eprintln!(
            "{label}: peak |j|={peak:.3e}, norm={:.2e}, drift={:.2e}",
            run.worst_norm_error, run.energy_drift
        );
        assert!(peak.is_finite() && peak > 1e-8);
        assert!(
            run.worst_norm_error < 1e-9,
            "{label}: norm={:e}",
            run.worst_norm_error
        );
        assert!(
            run.energy_drift < 0.05,
            "{label}: drift={:e}",
            run.energy_drift
        );
    }

    // Spinor CuH: plain LDA (no +U) and LDA+U.
    for (label, hubbard) in [("spinor plain", None), ("spinor +U", Some(CU_HUBBARD))] {
        let sp = solve(&cuh_cell("lda-fr", true, hubbard));
        let sp_sampler = sp.sampler();
        let mut req = RtRequest::new([1., 0., 0.], 1e-3, 0.08, 12);
        req.kernel = RtKernel::Adiabatic;
        req.formulation = Formulation::Fixed;
        let run = propagate(&sp_sampler, &req).unwrap();
        let peak = run.along.iter().fold(0f64, |m, v| m.max(v.abs()));
        eprintln!(
            "{label}: peak |j|={peak:.3e}, norm={:.2e}, drift={:.2e}",
            run.worst_norm_error, run.energy_drift
        );
        assert!(peak.is_finite() && peak > 1e-8);
        assert!(
            run.worst_norm_error < 1e-9,
            "{label}: norm={:e}",
            run.worst_norm_error
        );
        assert!(
            run.energy_drift < 0.05,
            "{label}: drift={:e}",
            run.energy_drift
        );
    }
}

#[test]
fn crystal_dielectric_adiabatic_hubbard_u_matches_realtime() {
    use mandacaru_models::time_spectrum::{dielectric_function, Window};

    let solved = solve(&cuh_cell("lda-sr", false, Some(CU_HUBBARD)));
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let damping = 0.12;
    let frequencies = [0.05, 0.15, 0.30];

    let mut req_hartree = OptRequest::new(frequencies.to_vec(), damping, OptKernel::Hartree);
    req_hartree.cutoff = 1.5;
    let eps_hartree = dielectric(&sampler, &mesh, &req_hartree).unwrap();

    let mut req_adiabatic = OptRequest::new(frequencies.to_vec(), damping, OptKernel::Adiabatic);
    req_adiabatic.cutoff = 1.5;
    let eps_adiabatic = dielectric(&sampler, &mesh, &req_adiabatic).unwrap();

    let xc_diff = (eps_adiabatic.static_tensor[0][0] - eps_hartree.static_tensor[0][0]).abs();
    eprintln!(
        "CuH +U adiabatic: eps_xx(0)={:.4}, hartree eps_xx(0)={:.4}, diff={xc_diff:.3e}",
        eps_adiabatic.static_tensor[0][0], eps_hartree.static_tensor[0][0]
    );
    assert!(
        xc_diff > 1e-4,
        "CuH +U adiabatic vs hartree static diff too small: {xc_diff:e}"
    );

    let dt = 0.15;
    let steps = 400;
    let strength = 1e-3;
    let mut rt_req = RtRequest::new([1., 0., 0.], strength, dt, steps);
    rt_req.kernel = RtKernel::Adiabatic;
    let plus = propagate(&sampler, &rt_req).unwrap();
    let mut minus = rt_req.clone();
    minus.strength = -strength;
    let minus = propagate(&sampler, &minus).unwrap();
    let odd: Vec<f64> = plus
        .corrected
        .iter()
        .zip(&minus.corrected)
        .map(|(a, b)| 0.5 * (a - b))
        .collect();
    let rt_eps = dielectric_function(
        &solved.ctx,
        &odd,
        dt,
        strength,
        &frequencies,
        damping,
        Window::Exponential,
    )
    .unwrap()
    .values
    .as_slice()
    .to_vec();

    let mut worst = 0f64;
    for (t, tensor) in rt_eps.iter().zip(&eps_adiabatic.tensor) {
        worst = worst.max((t - tensor[0][0]).norm() / tensor[0][0].norm());
    }
    eprintln!("CuH +U LDA adiabatic: worst relative diff vs RT {worst:.2e}");
    assert!(
        worst < 2e-2,
        "CuH +U adiabatic dielectric vs RT mismatch: {worst:e}"
    );
}
