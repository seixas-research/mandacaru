//! The finite-momentum loss spectrum, the second-harmonic tensor and the G0W0 quasiparticle
//! energies in the scalar of the crystal's precision. A float64 crystal is the arithmetic it
//! always was: each test prints the bits of its results, so a change of the code that must not
//! move them shows the same line before and after. A float32 crystal runs in float32 and follows
//! the float64 calculation of the same cell with the measured differences printed.
//! Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::*;
use mandacaru_math::{storage::Precision, Context, C64};
use mandacaru_paw::generate::core_hole::{generate_core_hole, CoreHole};
use mandacaru_periodic::{
    bloch_mesh::{MeshIndex, Sampler},
    gw::{bands::gw_band_structure, exchange_limit, g0w0, GwRequest},
    optics::{
        dielectric::Kernel,
        eels::{eels_spectrum, EelsRequest, EelsSpectrum},
        nlo::{shg, NloRequest, ShgSpectrum},
        xas::{xas, Broadening, XasRequest},
    },
    setup::parse::{create_setup, AtomSpec, SetupInput},
    solver::Options,
};
use nalgebra::Matrix3;
use std::sync::Arc;

/// A running hash of the bits of a sequence of numbers.
#[derive(Default)]
struct Bits(u64);

impl Bits {
    fn real(&mut self, x: f64) {
        self.0 = self.0.rotate_left(7) ^ x.to_bits();
    }
    fn complex(&mut self, z: C64) {
        self.real(z.re);
        self.0 = self.0.rotate_left(31) ^ z.im.to_bits();
    }
}

fn eels_bits(s: &EelsSpectrum) -> u64 {
    let mut bits = Bits::default();
    s.epsilon_macro
        .iter()
        .chain(&s.epsilon_no_lf)
        .for_each(|z| bits.complex(*z));
    s.loss_function.iter().for_each(|x| bits.real(*x));
    for x in s.q_cartesian {
        bits.real(x);
    }
    for x in [s.q_norm, s.plasmon_peak_energy, s.plasmon_peak_loss] {
        bits.real(x);
    }
    bits.0
}

fn shg_bits(s: &ShgSpectrum) -> u64 {
    let mut bits = Bits::default();
    for t in s.tensor.iter().chain(&s.tensor_pm_per_v) {
        t.iter().flatten().flatten().for_each(|z| bits.complex(*z));
    }
    s.static_tensor
        .iter()
        .flatten()
        .flatten()
        .chain(s.static_tensor_pm_per_v.iter().flatten().flatten())
        .for_each(|x| bits.real(*x));
    bits.real(s.residual);
    bits.0
}

fn eels_request(kernel: Kernel) -> EelsRequest {
    let mut request = EelsRequest::new([0.5, 0., 0.], vec![0.1, 0.25, 0.4], 0.02, 1.0);
    request.kernel = kernel;
    request
}

#[test]
fn float64_eels_bits_of_every_kernel_on_lih() {
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    for kernel in [Kernel::Independent, Kernel::Hartree, Kernel::Adiabatic] {
        let s = eels_spectrum(&sampler, &mesh, &eels_request(kernel)).unwrap();
        eprintln!(
            "bits LiH eels {}: {:016x} ({} G, {} k)",
            kernel.name(),
            eels_bits(&s),
            s.g_vectors,
            s.ibz_k_points
        );
    }
}

#[test]
fn float64_second_harmonic_bits_on_lih() {
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    for reduce in [true, false] {
        let mut request = NloRequest::new(vec![0.05, 0.1], 0.01);
        request.reduce = reduce;
        let s = shg(&sampler, &mesh, &request).unwrap();
        eprintln!(
            "bits LiH shg reduce={reduce}: {:016x} ({} k, {} operations, centrosymmetric {})",
            shg_bits(&s),
            s.kpoints,
            s.operations,
            s.centrosymmetric
        );
    }
}

fn gw_request() -> GwRequest {
    GwRequest {
        cutoff: 1.0,
        bands: Some((1, 1)),
        ..GwRequest::default()
    }
}

#[test]
fn float64_g0w0_bits_on_lih() {
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let mut bits = Bits::default();
    bits.real(exchange_limit(&sampler, &mesh));
    let gw = g0w0(&sampler, &mesh, &gw_request()).unwrap();
    for s in &gw.states {
        for x in [s.e_ks, s.sigma_x, s.sigma_c, s.v_xc, s.z, s.e_qp] {
            bits.real(x);
        }
    }
    gw.qp_eigenvalues
        .iter()
        .flatten()
        .for_each(|x| bits.real(*x));
    for x in [
        gw.ks_direct_gap,
        gw.qp_direct_gap,
        gw.exchange_cutoff,
        gw.omega_p,
    ] {
        bits.real(x);
    }
    eprintln!(
        "bits LiH g0w0: {:016x} ({} states, gap {:.6} to {:.6}, ibz {}/{} k, {}/{} q)",
        bits.0,
        gw.states.len(),
        gw.ks_direct_gap,
        gw.qp_direct_gap,
        gw.ibz_kpoints,
        gw.full_kpoints,
        gw.ibz_qpoints,
        mesh.points()
    );
    let path = [[0., 0., 0.], [0.25, 0., 0.], [0.5, 0., 0.]];
    let b = gw_band_structure(&sampler, &mesh, &gw, &path).unwrap();
    let mut bits = Bits::default();
    for x in b
        .ks_eigenvalues
        .iter()
        .chain(&b.qp_eigenvalues)
        .flatten()
        .flatten()
    {
        bits.real(*x);
    }
    for x in [b.vbm_ha, b.cbm_ha, b.direct_gap_ha, b.indirect_gap_ha] {
        bits.real(x);
    }
    eprintln!("bits LiH gw bands: {:016x}", bits.0);
}

/// The largest `|a - b|` of two sequences, relative to the largest `|b|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
        / scale.max(1e-300)
}

fn flat(z: &[C64]) -> Vec<f64> {
    z.iter().flat_map(|z| [z.re, z.im]).collect()
}

#[test]
fn float32_eels_runs_in_float32_and_follows_float64_on_lih() {
    let (solved64, solved32) = (lih_solved(), solve_in_precision_f32(&lih("lda-sr")));
    let (s64, s32) = (solved64.sampler(), solved32.sampler());
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    for kernel in [Kernel::Independent, Kernel::Hartree, Kernel::Adiabatic] {
        let a = eels_spectrum(&s64, &mesh, &eels_request(kernel)).unwrap();
        let b = eels_spectrum(&s32, &mesh, &eels_request(kernel)).unwrap();
        assert_eq!(a.precision, Precision::Float64);
        assert_eq!(b.precision, Precision::Float32);
        let (eps, loss) = (
            relative(&flat(&b.epsilon_macro), &flat(&a.epsilon_macro)),
            relative(&b.loss_function, &a.loss_function),
        );
        eprintln!(
            "float32 LiH eels {}: epsilon off by {eps:.3e}, loss off by {loss:.3e}, peak loss {:.6} against {:.6}",
            kernel.name(),
            b.plasmon_peak_loss,
            a.plasmon_peak_loss
        );
        assert!(
            eps < 1e-2 && loss < 1e-1,
            "{}: {eps:.3e} {loss:.3e}",
            kernel.name()
        );
    }
}

/// A hexagonal boron nitride monolayer (D3h, polar: its second-harmonic tensor is not zero), PBE,
/// on the 2x2x1 mesh reduced by its space group, solved in `precision`: the float32 iteration
/// stops at the density its arithmetic reaches.
macro_rules! boron_nitride_in {
    ($name:ident, $r:ty, $precision:expr) => {
        fn $name(ctx: &Context) -> Solved<$r> {
            let precision = $precision;
            let a = 4.73;
            let datasets = vec![
                Arc::new(crate::setup_shells_support::dataset(ctx, "pbe-sr", "B")),
                Arc::new(crate::setup_shells_support::dataset(ctx, "pbe-sr", "N")),
            ];
            let atom = |species: usize, symbol: &str, f: f64| AtomSpec {
                species,
                symbol: symbol.into(),
                fractional: [f, f, 0.5],
                moment: 0.0,
            };
            let input = SetupInput {
                mesh: Some(([2, 2, 1], true)),
                recipes: None,
                projector_basis: "raw".into(),
                lattice: Matrix3::new(
                    a,
                    0.5 * a,
                    0.0,
                    0.0,
                    0.5 * 3.0f64.sqrt() * a,
                    0.0,
                    0.0,
                    0.0,
                    16.0,
                ),
                grid_shape: [10, 10, 20],
                atoms: vec![atom(0, "B", 1.0 / 3.0), atom(1, "N", 2.0 / 3.0)],
                kpoints_frac: vec![],
                weights: vec![],
                functional: "pbe".into(),
                precision: precision.into(),
                basis_size: "SZ".into(),
                spinor: false,
                spin: false,
                symmetry: true,
                collinear: Default::default(),
                filter_cutoff: None,
                sigma: None,
                dataset_files: None,
                hubbard_u: None,
                charge: None,
            };
            let setup = Arc::new(create_setup(ctx, input, datasets).unwrap());
            let crystal = Arc::new(setup.build_in::<$r>(ctx).unwrap());
            let state = Arc::new(
                crystal
                    .solve(&Options {
                        tolerance: 1e-6,
                        density_tolerance: 1e-5,
                        width: 1e-4,
                        ..Options::default()
                    })
                    .unwrap(),
            );
            assert!(
                state.converged,
                "the SCF of h-BN at {precision} did not converge"
            );
            Solved {
                ctx: ctx.clone(),
                setup,
                crystal,
                state,
            }
        }
    };
}
boron_nitride_in!(boron_nitride, f64, "float64");
boron_nitride_in!(boron_nitride_f32, f32, "float32");

#[test]
fn float32_second_harmonic_runs_in_float32_and_follows_float64_on_boron_nitride() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (solved64, solved32) = (boron_nitride(&ctx), boron_nitride_f32(&ctx));
    let (s64, s32) = (solved64.sampler(), solved32.sampler());
    let mesh = MeshIndex::new([2, 2, 1], [0.; 3]).unwrap();
    let request = NloRequest::new(vec![0.02], 0.005);
    let a = shg(&s64, &mesh, &request).unwrap();
    let b = shg(&s32, &mesh, &request).unwrap();
    assert_eq!(a.precision, Precision::Float64);
    assert_eq!(b.precision, Precision::Float32);
    assert!(!b.centrosymmetric);
    let tensor = |s: &ShgSpectrum| -> Vec<f64> {
        flat(
            &s.tensor
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
        )
    };
    let off = relative(&tensor(&b), &tensor(&a));
    let (yyy32, yyy64) = (
        b.static_tensor_pm_per_v[1][1][1],
        a.static_tensor_pm_per_v[1][1][1],
    );
    eprintln!(
        "float32 h-BN shg: tensor off by {off:.3e}, static chi_yyy {yyy32:.6} against {yyy64:.6} pm/V"
    );
    assert!(yyy64.abs() > 1e-2, "h-BN chi_yyy must be nonzero: {yyy64}");
    assert!(off < 1e-1, "tensor off by {off:.3e}");
}

#[test]
fn float32_g0w0_runs_in_float32_and_follows_float64_on_lih() {
    let (solved64, solved32) = (lih_solved(), solve_in_precision_f32(&lih("lda-sr")));
    let (s64, s32) = (solved64.sampler(), solved32.sampler());
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let a = g0w0(&s64, &mesh, &gw_request()).unwrap();
    let b = g0w0(&s32, &mesh, &gw_request()).unwrap();
    assert_eq!(a.precision, Precision::Float64);
    assert_eq!(b.precision, Precision::Float32);
    let correction = |g: &mandacaru_periodic::gw::GwResult| -> Vec<f64> {
        g.states.iter().map(|s| s.e_qp - s.e_ks).collect()
    };
    eprintln!(
        "float32 LiH g0w0: gap {:.6} -> {:.6} (float64 {:.6} -> {:.6}); corrections {:?} against {:?}",
        b.ks_direct_gap, b.qp_direct_gap, a.ks_direct_gap, a.qp_direct_gap, correction(&b), correction(&a)
    );
    let off = relative(&correction(&b), &correction(&a));
    assert!(
        (b.qp_direct_gap - a.qp_direct_gap).abs() < 5e-3,
        "gap off by {:.3e}",
        (b.qp_direct_gap - a.qp_direct_gap).abs()
    );
    assert!(off < 5e-2, "corrections off by {off:.3e}");
    let path = [[0., 0., 0.], [0.25, 0., 0.], [0.5, 0., 0.]];
    let band64 = gw_band_structure(&s64, &mesh, &a, &path).unwrap();
    let band32 = gw_band_structure(&s32, &mesh, &b, &path).unwrap();
    let levels = |b: &mandacaru_periodic::gw::bands::GwBandStructure| -> Vec<f64> {
        b.qp_eigenvalues
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect()
    };
    let off = (band32.indirect_gap_ha - band64.indirect_gap_ha).abs();
    eprintln!(
        "float32 LiH gw bands: indirect gap {:.6} against {:.6}; levels off by {:.3e}",
        band32.indirect_gap_ha,
        band64.indirect_gap_ha,
        relative(&levels(&band32), &levels(&band64))
    );
    assert!(off < 5e-3, "band gap off by {off:.3e}");
}

/// The C K edge of carbon monoxide with a half core hole, solved in `precision` at Gamma.
macro_rules! co_k_edge_in {
    ($name:ident, $r:ty, $precision:expr) => {
        fn $name(
            ctx: &Context,
        ) -> (
            Arc<mandacaru_periodic::setup::PeriodicSetup>,
            Arc<mandacaru_periodic::Crystal<$r>>,
            Arc<mandacaru_periodic::PeriodicResult<$r>>,
        ) {
            let precision = $precision;
            let l = 12.0;
            let dz = 2.132 / l;
            let atom = |species: usize, symbol: &str, z: f64| AtomSpec {
                species,
                symbol: symbol.into(),
                fractional: [0.5, 0.5, z],
                moment: 0.0,
            };
            let dataset = |symbol: &str, hole: &str| {
                Arc::new(
                    generate_core_hole(
                        ctx,
                        symbol,
                        "pbe",
                        mandacaru_models::relativity::Treatment::Scalar,
                        &CoreHole::parse(hole).unwrap(),
                    )
                    .unwrap()
                    .dataset,
                )
            };
            let input = SetupInput {
                lattice: Matrix3::new(l, 0., 0., 0., l, 0., 0., 0., l),
                grid_shape: [12, 12, 12],
                atoms: vec![atom(0, "C", 0.5 - 0.5 * dz), atom(1, "O", 0.5 + 0.5 * dz)],
                kpoints_frac: Vec::new(),
                weights: Vec::new(),
                mesh: Some(([1, 1, 1], true)),
                functional: "pbe".into(),
                precision: precision.into(),
                basis_size: "SZ".into(),
                spinor: false,
                spin: false,
                symmetry: false,
                collinear: Default::default(),
                filter_cutoff: None,
                sigma: None,
                dataset_files: None,
                hubbard_u: None,
                charge: None,
                recipes: None,
                projector_basis: "raw".into(),
            };
            let setup = Arc::new(
                create_setup(ctx, input, vec![dataset("C", "hch1s"), dataset("O", "gs")]).unwrap(),
            );
            let crystal = Arc::new(setup.build_in::<$r>(ctx).unwrap());
            let state = Arc::new(
                crystal
                    .solve(&Options {
                        tolerance: 1e-5,
                        density_tolerance: 1e-4,
                        width: 1e-4,
                        ..Options::default()
                    })
                    .unwrap(),
            );
            (setup, crystal, state)
        }
    };
}
co_k_edge_in!(co_k_edge, f64, "float64");
co_k_edge_in!(co_k_edge_f32, f32, "float32");

#[test]
fn float32_x_ray_absorption_runs_in_float32_and_follows_float64_on_co() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let request = XasRequest {
        absorbing_atom: 0,
        core_hole: CoreHole::parse("hch1s").unwrap(),
        energies_ha: vec![10.0, 10.5, 11.0],
        broadening: Broadening::Gaussian { fwhm: 0.05 },
        dscf_onset_ha: None,
        polarization: Some([0., 0., 1.]),
    };
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let (setup64, crystal64, state64) = co_k_edge(&ctx);
    let (setup32, crystal32, state32) = co_k_edge_f32(&ctx);
    let a = xas(
        &Sampler::new(&crystal64, &state64, &setup64).unwrap(),
        &mesh,
        &request,
    )
    .unwrap();
    let b = xas(
        &Sampler::new(&crystal32, &state32, &setup32).unwrap(),
        &mesh,
        &request,
    )
    .unwrap();
    assert_eq!(a.precision, Precision::Float64);
    assert_eq!(b.precision, Precision::Float32);
    let strengths = |r: &mandacaru_periodic::optics::xas::XasResult| -> Vec<f64> {
        r.transitions.iter().map(|t| t.osc_iso).collect()
    };
    let (off, lumo) = (
        relative(&strengths(&b), &strengths(&a)),
        (b.lumo_ha - a.lumo_ha).abs(),
    );
    eprintln!(
        "float32 CO xas: {} transitions, strengths off by {off:.3e}, LUMO off by {lumo:.3e} Ha, sigma_z off by {:.3e}",
        b.transitions.len(),
        relative(&b.sigma_z, &a.sigma_z)
    );
    assert_eq!(a.transitions.len(), b.transitions.len());
    assert!(
        off < 1e-1 && lumo < 5e-3,
        "strengths off by {off:.3e}, LUMO by {lumo:.3e}"
    );
}

/// The float32 SCF of zinc-blende GaAs (PBE, SZ, Gamma, a Fermi-Dirac width of 1e-4 Ha) stops at
/// the floor of its arithmetic. The Hamiltonian spans tens of Hartree over a gap of tenths, so
/// the density float32 gives out jitters by 1e-3 to 5e-3 of 28 electrons from one iteration to
/// the next, above the tolerance float32 is raised to (5e-5); the iteration used to run the 300
/// iterations out without converging. The rule that ends it (`at_arithmetic_floor`) is float32's
/// alone.
#[test]
fn float32_scf_of_gallium_arsenide_stops_at_the_floor_of_its_arithmetic() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let h = 0.5 * 10.683;
    let datasets = vec![
        Arc::new(crate::setup_shells_support::dataset(&ctx, "pbe-sr", "Ga")),
        Arc::new(crate::setup_shells_support::dataset(&ctx, "pbe-sr", "As")),
    ];
    let atom = |species: usize, symbol: &str, f: f64| AtomSpec {
        species,
        symbol: symbol.into(),
        fractional: [f; 3],
        moment: 0.0,
    };
    macro_rules! solve_in {
        ($r:ty, $precision:expr) => {{
            let precision: &str = $precision;
            let input = SetupInput {
                mesh: None,
                recipes: None,
                projector_basis: "raw".into(),
                lattice: Matrix3::new(0.0, h, h, h, 0.0, h, h, h, 0.0),
                grid_shape: [12, 12, 12],
                atoms: vec![atom(0, "Ga", 0.0), atom(1, "As", 0.25)],
                kpoints_frac: vec![[0., 0., 0.]],
                weights: vec![1.],
                functional: "pbe".into(),
                precision: precision.into(),
                basis_size: "SZ".into(),
                spinor: false,
                spin: false,
                symmetry: false,
                collinear: Default::default(),
                filter_cutoff: None,
                sigma: None,
                dataset_files: None,
                hubbard_u: None,
                charge: None,
            };
            let setup = create_setup(&ctx, input, datasets.clone()).unwrap();
            let crystal = setup.build_in::<$r>(&ctx).unwrap();
            crystal
                .solve(&Options {
                    width: 1e-4,
                    ..Options::default()
                })
                .unwrap()
        }};
    }
    let (s64, s32) = (solve_in!(f64, "float64"), solve_in!(f32, "float32"));
    eprintln!(
        "float32 GaAs SCF: converged {} in {} iterations (float64 {} in {}), energy {:.8} against {:.8}",
        s32.converged,
        s32.history.len(),
        s64.converged,
        s64.history.len(),
        s32.energy,
        s64.energy
    );
    assert!(s64.converged && s32.converged);
    assert!(s32.history.len() < 300, "ran the iterations out");
    assert!((f64::from(s32.energy) - s64.energy).abs() < 1e-3);
}
