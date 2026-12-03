//! The molecular DFT+U shell (`molecular::hubbard`) hands the model occupations in the real
//! (Cartesian) harmonics of the projector, while the Liechtenstein tensor is written in the
//! complex ones. These tests hold the bridge (`unitary_real_to_complex`, the rotation in
//! `shell_response` and `shell_linear`) to three independent references:
//!
//! - the harmonics themselves, pointwise (`math::angular`);
//! - the real-harmonic Slater tensor (`Basis::Real`) and a transcription of the paper's energy
//!   that uses nothing of the model's evaluation;
//! - physics: a molecule's energy and force do not depend on its orientation, and with an
//!   imaginary Hermitian occupation change (which carries no density) the singlet and triplet
//!   `A - B` kernels are equal and equal the second difference of the energy.
//!
//! The Dudarev form is invariant under the basis change and must not move by one bit.
use crate::paw_molecular_support;

use mandacaru_math::{angular, linalg::real_eigen, Context, C64};
use mandacaru_models::realtime::Kernel;
use mandacaru_models::{
    hubbard as model, hubbard::Form, hubbard::Hubbard, hubbard::Spin as Channels,
    hubbard_liechtenstein::evaluate_with_basis, hubbard_slater::Basis, hubbard_slater::Coupling,
    hubbard_slater::Ratios,
};
use mandacaru_molecular::{
    excitations::Response, excitations::Spin, excitations::Unrestricted,
    hubbard::unitary_real_to_complex, hubbard::MolecularHubbard, hubbard::MolecularHubbardShell,
    MeanField, MolecularIntegrals, ScfOptions,
};
use nalgebra::{DMatrix, DVector};
use paw_molecular_support::{analytic_shells, dataset, molecule_with, molecule_with_precision};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
}
fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    }
}
fn flat(m: &DMatrix<C64>) -> Vec<C64> {
    let p = m.nrows();
    (0..p * p).map(|i| m[(i / p, i % p)]).collect()
}
fn unflat(v: &[C64], p: usize) -> DMatrix<C64> {
    DMatrix::from_fn(p, p, |a, b| v[a * p + b])
}
/// A real symmetric matrix with the spectrum `eigs` in a random basis.
fn random_symmetric(eigs: &[f64], seed: u64) -> DMatrix<f64> {
    let p = eigs.len();
    let mut r = Lcg(seed);
    let a = DMatrix::from_fn(p, p, |_, _| r.next());
    let (_, q) = real_eigen((&a + a.transpose()) * 0.5).unwrap();
    &q * DMatrix::from_diagonal(&DVector::from_column_slice(eigs)) * q.transpose()
}
fn spectrum(p: usize, top: f64) -> Vec<f64> {
    (0..p).map(|k| top - 0.8 * k as f64 / p as f64).collect()
}

// ------------------------------------------------------------------ the harmonics

#[test]
fn the_real_to_complex_unitary_is_the_relation_of_the_engines_harmonics() {
    // `Y_lm = sum_m' U[m, m'] S_lm'` at random directions, with `Y = angular::complex` and
    // `S = angular::cartesian`, the harmonics the projectors of the molecular shell are built on.
    let mut rng = Lcg(2026);
    for l in [2usize, 3] {
        let u = unitary_real_to_complex(l);
        let identity = (&u * u.adjoint()) - DMatrix::<C64>::identity(2 * l + 1, 2 * l + 1);
        assert!(
            identity.iter().all(|z| z.norm() < 1e-15),
            "l = {l}: not unitary"
        );
        let mut worst = 0f64;
        for _ in 0..12 {
            let point = [rng.next() + 1.5, rng.next(), rng.next() - 0.5];
            for m in -(l as i32)..=(l as i32) {
                let row = (m + l as i32) as usize;
                let rotated: C64 = (-(l as i32)..=(l as i32))
                    .map(|k| u[(row, (k + l as i32) as usize)] * angular::cartesian(l, k, point))
                    .sum();
                worst = worst.max((rotated - angular::complex(l, m, point)).norm());
            }
        }
        println!("l = {l}: |Y - U S| = {worst:.3e}");
        assert!(worst < 1e-14, "l = {l}: {worst:e}");
    }
}

// ------------------------------------------------------------------ the shell bridge

/// The paper's Liechtenstein energy of the occupations `ns` (one or two spin channels) in the
/// orbital basis of `coupling`, written without the model's evaluation.
fn paper_energy(coupling: &Coupling, u: f64, j: f64, ns: &[DMatrix<f64>]) -> f64 {
    let p = coupling.p();
    let slater = coupling
        .integrals(u, j, &Ratios::default_for(coupling.l()).unwrap())
        .unwrap();
    let mut v = vec![0.; p.pow(4)];
    for (i, &k) in coupling.orders().iter().enumerate() {
        let t = coupling.tensor(k).unwrap();
        for (x, v) in v.iter_mut().enumerate() {
            *v += slater[i] * t[x];
        }
    }
    let spins: Vec<&DMatrix<f64>> = if ns.len() == 1 {
        vec![&ns[0], &ns[0]]
    } else {
        vec![&ns[0], &ns[1]]
    };
    let total = spins[0] + spins[1];
    let mut e = 0.;
    for (a, b, c, d) in (0..p.pow(4)).map(|x| (x / p.pow(3), x / p.pow(2) % p, x / p % p, x % p)) {
        let vv = v[((a * p + b) * p + c) * p + d];
        e += vv * total[(a, c)] * total[(b, d)];
        for s in &spins {
            e -= vv * s[(a, d)] * s[(b, c)];
        }
    }
    let (up, down) = (spins[0].trace(), spins[1].trace());
    let n = up + down;
    0.5 * e - (0.5 * u * n * (n - 1.) - 0.5 * j * (up * (up - 1.) + down * (down - 1.)))
}

fn shell_of(form: Form, l: usize, u: f64, j: f64) -> (MolecularHubbard, MolecularHubbardShell) {
    let p = 2 * l + 1;
    let ratios = Ratios::default_for(l).unwrap_or(Ratios {
        f4_f2: 0.625,
        f6_f2: None,
    });
    let shell = MolecularHubbardShell {
        atom: 0,
        symbol: "Cu".into(),
        l,
        u,
        j,
        ratios,
        weights: vec![1.],
        sphere_fraction: None,
        q_ao: DMatrix::zeros(1, p),
        q: DMatrix::zeros(1, p),
        metric: None,
    };
    (
        MolecularHubbard {
            form,
            projector: mandacaru_models::hubbard::Projector::Raw,
            shells: vec![shell.clone()],
        },
        shell,
    )
}

#[test]
fn the_liechtenstein_energy_of_real_harmonic_occupations_is_the_real_basis_energy() {
    // G-M4 of `dev_plan/DFTU_PLAN.md`: `shell_response` at occupations in the real harmonics
    // equals the real-harmonic tensor of the model and the paper's formula on that tensor, energy
    // and potential, for d and f, restricted and unrestricted, with and without J.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for l in [0usize, 1, 2, 3] {
        let p = 2 * l + 1;
        let real = Coupling::new(&ctx, l, Basis::Real).unwrap();
        for (u, j) in [(0.7, 0.0), (0.7, 0.1), (0.4, 0.4), (0.3, 0.6)] {
            let (hubbard, shell) = shell_of(Form::Liechtenstein, l, u, j);
            for channels in [1usize, 2] {
                let ns: Vec<DMatrix<f64>> = (0..channels)
                    .map(|c| random_symmetric(&spectrum(p, 0.9 - 0.1 * c as f64), 7 + c as u64))
                    .collect();
                let (energy, potentials) = hubbard.shell_response(&ctx, &shell, &ns).unwrap();
                let spin = if channels == 1 {
                    Channels::Restricted
                } else {
                    Channels::Unrestricted
                };
                let lifted: Vec<Vec<C64>> = ns
                    .iter()
                    .map(|n| flat(&n.map(|x| C64::new(x, 0.))))
                    .collect();
                let refs: Vec<&[C64]> = lifted.iter().map(|v| v.as_slice()).collect();
                let reference =
                    evaluate_with_basis(&ctx, u, j, l, Basis::Real, spin, &refs).unwrap();
                let paper = paper_energy(&real, u, j, &ns);
                println!(
                    "l = {l} U = {u} J = {j} channels = {channels}: E {energy:.12e}, \
                     |E - E_real tensor| {:.2e}, |E - paper| {:.2e}",
                    (energy - reference.energy).abs(),
                    (energy - paper).abs()
                );
                assert!(
                    (energy - reference.energy).abs() < 1e-12,
                    "l = {l}, J = {j}"
                );
                assert!((energy - paper).abs() < 1e-12, "l = {l}, J = {j}");
                for (c, v) in potentials.iter().enumerate() {
                    let expected = unflat(reference.potentials[c].as_slice(), p);
                    assert!(
                        (v.map(|x| C64::new(x, 0.)) - &expected).camax() < 1e-12,
                        "l = {l}, J = {j}, channel {c}: potential"
                    );
                }
                // E is nothing if V is not its derivative: a symmetric step of the first channel.
                let step = random_symmetric(&spectrum(p, 0.3), 31);
                let h = 1e-5;
                let moved = |s: f64| {
                    let mut moved = ns.clone();
                    moved[0] += &step * s;
                    hubbard.shell_response(&ctx, &shell, &moved).unwrap().0
                };
                let derivative = (moved(h) - moved(-h)) / (2. * h);
                // A restricted matrix stands for both spins: `E` counts it twice.
                let analytic = (potentials[0].transpose() * &step).trace() * (3 - channels) as f64;
                assert!(
                    (derivative - analytic).abs() < 1e-8 * analytic.abs().max(1.),
                    "l = {l}, J = {j}: dE = {derivative:e} against tr[V dn] = {analytic:e}"
                );
            }
        }
    }
}

/// The matrix `D` of the real harmonics under the rotation `r`: `S_k(r u) = sum_k' D[k, k'] S_k'(u)`,
/// fitted on random directions with the engine's own `angular::cartesian`.
fn harmonic_rotation(l: usize, r: &[[f64; 3]; 3]) -> DMatrix<f64> {
    let p = 2 * l + 1;
    let mut rng = Lcg(77);
    let points: Vec<[f64; 3]> = (0..4 * p)
        .map(|_| [rng.next() + 0.3, rng.next() - 0.2, rng.next() + 0.1])
        .collect();
    let value = |u: [f64; 3], k: usize| angular::cartesian(l, k as i32 - l as i32, u);
    let basis = DMatrix::from_fn(points.len(), p, |i, k| value(points[i], k));
    let turned = DMatrix::from_fn(points.len(), p, |i, k| {
        let u = points[i];
        value(
            [0, 1, 2].map(|a| (0..3).map(|b| r[a][b] * u[b]).sum::<f64>()),
            k,
        )
    });
    // Least squares: D^T = (B^T B)^-1 B^T T.
    let d = (basis.transpose() * &basis).try_inverse().unwrap() * basis.transpose() * &turned;
    let d = d.transpose();
    let check = (&turned - &basis * d.transpose()).amax();
    assert!(check < 1e-12, "l = {l}: the fit of D leaves {check:e}");
    d
}

#[test]
fn the_liechtenstein_shell_is_invariant_under_a_rotation_of_the_molecule() {
    // A rotation of space turns the real-harmonic occupations by `D n D^T` and the potential the
    // same way. A wrong sign or order of any `m` breaks this for a tilted axis, which the mirror
    // planes of a bond along z or x never probe. Before the rotation `E` moved by 1.5e-2 here (l = 2).
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    // R = Rz(0.7) Ry(1.1) Rx(-0.4): a generic rotation, no axis kept.
    let (a, b, c) = (0.7f64, 1.1f64, -0.4f64);
    let rz = [
        [a.cos(), -a.sin(), 0.],
        [a.sin(), a.cos(), 0.],
        [0., 0., 1.],
    ];
    let ry = [
        [b.cos(), 0., b.sin()],
        [0., 1., 0.],
        [-b.sin(), 0., b.cos()],
    ];
    let rx = [
        [1., 0., 0.],
        [0., c.cos(), -c.sin()],
        [0., c.sin(), c.cos()],
    ];
    let mul = |x: [[f64; 3]; 3], y: [[f64; 3]; 3]| {
        [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| x[i][k] * y[k][j]).sum::<f64>()))
    };
    let r = mul(rz, mul(ry, rx));
    for l in [2usize, 3] {
        let p = 2 * l + 1;
        let d = harmonic_rotation(l, &r);
        assert!((&d * d.transpose() - DMatrix::<f64>::identity(p, p)).amax() < 1e-12);
        let (hubbard, shell) = shell_of(Form::Liechtenstein, l, 0.7, 0.1);
        let ns: Vec<DMatrix<f64>> = (0..2)
            .map(|c| random_symmetric(&spectrum(p, 0.9 - 0.1 * c as f64), 17 + c as u64))
            .collect();
        let turned: Vec<DMatrix<f64>> = ns.iter().map(|n| &d * n * d.transpose()).collect();
        let (e, v) = hubbard.shell_response(&ctx, &shell, &ns).unwrap();
        let (e_turned, v_turned) = hubbard.shell_response(&ctx, &shell, &turned).unwrap();
        let moved = (e - e_turned).abs();
        let potential = v
            .iter()
            .zip(&v_turned)
            .map(|(v, w)| (&d * v * d.transpose() - w).amax())
            .fold(0., f64::max);
        println!("l = {l}: |E - E(rotated)| {moved:.3e}, |D V D^T - V(rotated)| {potential:.3e}");
        assert!(moved < 1e-12, "l = {l}: E moved by {moved:e}");
        assert!(potential < 1e-12, "l = {l}: V moved by {potential:e}");
    }
}

#[test]
fn the_dudarev_shell_is_evaluated_on_the_matrices_as_they_are() {
    // The Dudarev form is basis invariant: no rotation, no bit moves.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for l in [1usize, 2, 3] {
        let p = 2 * l + 1;
        let (hubbard, shell) = shell_of(Form::Dudarev, l, 0.7, 0.1);
        let ns = vec![
            random_symmetric(&spectrum(p, 0.9), 3),
            random_symmetric(&spectrum(p, 0.8), 4),
        ];
        let (energy, potentials) = hubbard.shell_response(&ctx, &shell, &ns).unwrap();
        let lifted: Vec<Vec<C64>> = ns
            .iter()
            .map(|n| flat(&n.map(|x| C64::new(x, 0.))))
            .collect();
        let refs: Vec<&[C64]> = lifted.iter().map(|v| v.as_slice()).collect();
        let direct = model::evaluate(
            &ctx,
            &Hubbard::with_form(0.7, 0.1, Form::Dudarev).unwrap(),
            l,
            Channels::Unrestricted,
            &refs,
        )
        .unwrap();
        assert_eq!(energy.to_bits(), direct.energy.to_bits(), "l = {l}");
        for (c, v) in potentials.iter().enumerate() {
            for a in 0..p {
                for b in 0..p {
                    let expected = direct.potentials[c].as_slice()[a * p + b].re;
                    assert_eq!(v[(a, b)].to_bits(), expected.to_bits(), "l = {l}");
                }
            }
        }
    }
}

// ------------------------------------------------------------------ a molecule: CuH

/// CuH along `direction`, centered in the 17 Bohr cell (bond length 2.76 Bohr).
fn copper_hydride(
    ctx: &Context,
    hubbard: Option<(&str, f64, f64)>,
    direction: [f64; 3],
) -> (MolecularIntegrals, usize) {
    let mut arrays = mandacaru_molecular::paw::Arrays::new();
    let copper = dataset::read(ctx, "lda-sr", "Cu");
    let electrons = copper.valence_charge.round() as usize + 1;
    let copper = dataset::species(ctx, &mut arrays, &copper);
    let hydrogen = dataset::species(ctx, &mut arrays, &dataset::read(ctx, "lda-sr", "H"));
    let mut extra = Vec::new();
    if let Some((form, u, j)) = hubbard {
        let request = format!(r#"{{"Cu": {{"l": "d", "U": {u}, "J": {j}, "form": "{form}"}}}}"#);
        extra.push(("hubbard", serde_json::Value::String(request)));
    }
    let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    let at = |sign: f64| direction.map(|x| 8.5 + sign * 1.38 * x / norm);
    let integrals = molecule_with(
        ctx,
        &[29, 1],
        &[at(-1.), at(1.)],
        17.,
        0.5,
        (vec![copper, hydrogen], vec![0, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1, 2]),
        &extra,
    );
    (integrals, electrons)
}
fn converged(integrals: &MolecularIntegrals, electrons: usize) -> MeanField {
    let state = integrals
        .kohn_sham("lda", [electrons / 2, electrons / 2], false, &options())
        .unwrap();
    assert!(state.converged);
    state
}

// ------------------------------------------------------------------ the +U kernel

/// `d^2 E / ds^2` of the paper's energy (real-harmonic tensor, occupations as they are) along the
/// Hermitian changes `dn` of the real-harmonic occupations `n0`, one matrix per spin channel.
fn second_difference(
    coupling: &Coupling,
    (u, j): (f64, f64),
    n0: &[DMatrix<f64>],
    dn: &[DMatrix<C64>],
    s: f64,
) -> f64 {
    // `E` of a complex Hermitian occupation: the paper's expression with `n^s_ab` complex. The
    // energy is quadratic, so the transcription below keeps the real part of each product.
    let at = |t: f64| -> f64 {
        let ns: Vec<DMatrix<C64>> = n0
            .iter()
            .zip(dn)
            .map(|(a, b)| a.map(|x| C64::new(x, 0.)) + b * C64::new(t, 0.))
            .collect();
        complex_paper_energy(coupling, u, j, &ns)
    };
    (at(s) + at(-s) - 2. * at(0.)) / (s * s)
}
fn complex_paper_energy(coupling: &Coupling, u: f64, j: f64, ns: &[DMatrix<C64>]) -> f64 {
    let p = coupling.p();
    let slater = coupling
        .integrals(u, j, &Ratios::default_for(coupling.l()).unwrap())
        .unwrap();
    let mut v = vec![0.; p.pow(4)];
    for (i, &k) in coupling.orders().iter().enumerate() {
        let t = coupling.tensor(k).unwrap();
        for (x, v) in v.iter_mut().enumerate() {
            *v += slater[i] * t[x];
        }
    }
    let spins: Vec<&DMatrix<C64>> = if ns.len() == 1 {
        vec![&ns[0], &ns[0]]
    } else {
        vec![&ns[0], &ns[1]]
    };
    let total = spins[0] + spins[1];
    let mut e = 0.;
    for (a, b, c, d) in (0..p.pow(4)).map(|x| (x / p.pow(3), x / p.pow(2) % p, x / p % p, x % p)) {
        let vv = v[((a * p + b) * p + c) * p + d];
        e += vv * (total[(a, c)] * total[(b, d)]).re;
        for s in &spins {
            e -= vv * (s[(a, d)] * s[(b, c)]).re;
        }
    }
    let (up, down) = (spins[0].trace().re, spins[1].trace().re);
    let n = up + down;
    0.5 * e - (0.5 * u * n * (n - 1.) - 0.5 * j * (up * (up - 1.) + down * (down - 1.)))
}
fn trial(n: usize, seed: u64) -> DVector<f64> {
    let mut r = Lcg(seed);
    DVector::from_fn(n, |_, _| r.next())
}
fn dense(response: &Response<'_>) -> (DMatrix<f64>, DMatrix<f64>) {
    let n = response.dimension();
    let identity = DMatrix::identity(n, n);
    (
        response.sum(&identity).unwrap(),
        response.difference(&identity).unwrap(),
    )
}
/// The smallest `A - B` entry (Hartree) a +U kernel test accepts: measurably nonzero.
const MIN_HUBBARD_KERNEL: f64 = 1e-5;

#[test]
fn the_liechtenstein_antisymmetric_kernel_is_the_second_difference_of_the_physical_energy() {
    // An imaginary Hermitian change of the occupations carries no density: with a pure
    // functional the whole of `A - B - Delta` is the +U term, so the singlet and the triplet
    // kernels are equal, and the bilinear form `4 y1 (A - B - Delta) y2` is the mixed second
    // difference of the Liechtenstein energy of the real-harmonic tensor, a formula that shares
    // nothing with the rotation under test. CuH, U = 20 eV, J = 3 eV (before the rotation:
    // singlet against triplet 1.1e-3 Ha, the oracle off by 23 to 100 percent).
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (integrals, electrons) =
        copper_hydride(&ctx, Some(("liechtenstein", 20., 3.)), [0., 0., 1.]);
    let hubbard = integrals
        .corrections
        .as_ref()
        .unwrap()
        .hubbard
        .as_ref()
        .unwrap()
        .clone();
    let shell = &hubbard.shells[0];
    let real = Coupling::new(&ctx, 2, Basis::Real).unwrap();
    let state = converged(&integrals, electrons);
    let mut singlet = None;
    for spin in [Spin::Singlet, Spin::Triplet] {
        let response = Response::new(&integrals, &state, spin, Kernel::Adiabatic).unwrap();
        let (o, v) = (response.occupied(), response.virtual_orbitals());
        let c = response.orbitals();
        let (po, pv) = (
            c.columns(0, o).transpose() * &shell.q,
            c.columns(o, v).transpose() * &shell.q,
        );
        let (_, difference) = dense(&response);
        let delta = DMatrix::from_diagonal(&DVector::from_column_slice(response.delta()));
        let kernel = &difference - &delta;
        assert!(
            kernel.amax() > MIN_HUBBARD_KERNEL,
            "{spin:?}: the +U kernel vanishes"
        );
        match &singlet {
            None => singlet = Some(kernel.clone()),
            Some(first) => {
                let gap = (first - &kernel).amax();
                println!(
                    "singlet against triplet A - B - Delta: {gap:.3e} of {:.3e}",
                    kernel.amax()
                );
                assert!(
                    gap < 1e-12 * kernel.amax(),
                    "singlet and triplet kernels differ by {gap:e}"
                );
            }
        }
        let n0 = shell.q.transpose() * state.densities[0].map(|z| z.re) * &shell.q;
        let (mut worst, mut scale) = (0f64, 0f64);
        for pair in 0..6 {
            let (y1, y2) = (trial(o * v, 100 + pair), trial(o * v, 200 + pair));
            let change = |y: &DVector<f64>| -> Vec<DMatrix<C64>> {
                let d = po.transpose() * response.matrix(y.as_slice()) * &pv;
                let dn = (&d - d.transpose()).map(|x| C64::new(0., x));
                match spin {
                    Spin::Singlet => vec![dn],
                    _ => vec![dn.clone(), -&dn],
                }
            };
            let n0s = match spin {
                Spin::Singlet => vec![n0.clone()],
                _ => vec![n0.clone(), n0.clone()],
            };
            let q = |y: &DVector<f64>| {
                second_difference(&real, (shell.u, shell.j), &n0s, &change(y), 0.05)
            };
            let (sum, dif) = (&y1 + &y2, &y1 - &y2);
            let bilinear = 0.25 * (q(&sum) - q(&dif));
            let column = DMatrix::from_column_slice(o * v, 1, y2.as_slice());
            let engine = 4. * y1.dot(&response.antisymmetric_kernel(&column).unwrap().column(0));
            scale = scale.max(engine.abs());
            worst = worst.max((engine - bilinear).abs());
        }
        println!("{spin:?}: |kernel - oracle| {worst:.3e} of {scale:.3e}");
        assert!(
            scale > MIN_HUBBARD_KERNEL * 1e-2,
            "{spin:?}: kernel scale {scale:e}"
        );
        assert!(
            worst < 1e-9 * scale.max(1e-3),
            "{spin:?}: {worst:e} against a scale {scale:e}"
        );
    }
    // The unrestricted CuH+, spin channels apart.
    let cation = integrals
        .kohn_sham("lda", [electrons / 2, electrons / 2 - 1], true, &options())
        .unwrap();
    assert!(cation.converged);
    let response = Unrestricted::new(&integrals, &cation, Kernel::Adiabatic).unwrap();
    let n0: Vec<DMatrix<f64>> = (0..2)
        .map(|s| shell.q.transpose() * cation.densities[s].map(|z| z.re) * &shell.q)
        .collect();
    let (mut worst, mut scale) = (0f64, 0f64);
    for pair in 0..6 {
        let (y1, y2) = (
            trial(response.dimension(), 300 + pair),
            trial(response.dimension(), 400 + pair),
        );
        let change = |y: &DVector<f64>| -> Vec<DMatrix<C64>> {
            let blocks = response.matrices(y.as_slice());
            (0..2)
                .map(|s| {
                    let (o, v) = response.channel(s);
                    let c = response.orbitals(s);
                    let (po, pv) = (
                        c.columns(0, o).transpose() * &shell.q,
                        c.columns(o, v).transpose() * &shell.q,
                    );
                    let d = po.transpose() * &blocks[s] * &pv;
                    (&d - d.transpose()).map(|x| C64::new(0., x))
                })
                .collect()
        };
        let q =
            |y: &DVector<f64>| second_difference(&real, (shell.u, shell.j), &n0, &change(y), 0.05);
        let bilinear = 0.25 * (q(&(&y1 + &y2)) - q(&(&y1 - &y2)));
        let column = DMatrix::from_column_slice(y2.len(), 1, y2.as_slice());
        let kernel = response.antisymmetric_kernel(&column).unwrap();
        let (b1, bk) = (
            response.matrices(y1.as_slice()),
            response.matrices(kernel.column(0).as_slice()),
        );
        let engine = 2. * (0..2).map(|s| b1[s].dot(&bk[s])).sum::<f64>();
        scale = scale.max(engine.abs());
        worst = worst.max((engine - bilinear).abs());
    }
    println!("CuH+: |kernel - oracle| {worst:.3e} of {scale:.3e}");
    assert!(
        scale > MIN_HUBBARD_KERNEL * 1e-2,
        "CuH+: kernel scale {scale:e}"
    );
    assert!(
        worst < 1e-9 * scale.max(1e-3),
        "CuH+: {worst:e} against a scale {scale:e}"
    );
}

#[test]
fn spinor_molecule_dft_plus_u_scf_and_analytic_forces_match_finite_differences() {
    use mandacaru_math::{Geometry, LengthUnit};
    use mandacaru_molecular::paw::Arrays;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let electrons = (dataset::read(&ctx, "lda-fr", "Cu").valence_charge
        + dataset::read(&ctx, "lda-fr", "H").valence_charge)
        .round() as usize;
    let base_pos = [[7.0, 7.0, 5.62], [7.0, 7.0, 8.38]];
    let file = |set: &str, e: &str| {
        root.join(set)
            .join(format!("{e}.parquet"))
            .to_string_lossy()
            .into_owned()
    };

    let build_spinor_cuh = |spec: &str| -> MolecularIntegrals {
        let extra = vec![
            ("spin_orbit", serde_json::json!(true)),
            ("hubbard", serde_json::Value::String(spec.to_string())),
        ];
        molecule_with(
            &ctx,
            &[29, 1],
            &base_pos,
            14.,
            0.4,
            (
                vec![
                    serde_json::json!({ "file": file("lda-fr", "Cu") }),
                    serde_json::json!({ "file": file("lda-fr", "H") }),
                ],
                vec![0, 1],
                Arrays::new(),
            ),
            "raw",
            &analytic_shells(&[0, 1, 2]),
            &extra,
        )
    };

    let displace = |base: &MolecularIntegrals, dz: f64| -> MolecularIntegrals {
        let mut pos = base_pos;
        pos[1][2] += dz;
        let geom = Geometry::new(
            base.geometry.numbers().to_vec(),
            pos.to_vec(),
            *base.geometry.cell(),
            base.geometry.pbc(),
            LengthUnit::Bohr,
        )
        .unwrap();
        base.at_geometry(geom).unwrap()
    };

    for (label, spec) in [
        (
            "dudarev",
            r#"{"Cu": {"l": "d", "U": 6.0, "J": 0.5, "form": "dudarev"}}"#,
        ),
        (
            "liechtenstein-ratios",
            r#"{"Cu": {"l": "d", "U": 6.0, "J": 0.9, "form": "liechtenstein", "f4_f2": 0.72}}"#,
        ),
    ] {
        let integrals = build_spinor_cuh(spec);
        let state = integrals
            .spinor_kohn_sham("lda", electrons, &options())
            .unwrap();
        assert!(state.converged, "{label}: spinor SCF did not converge");
        assert!(state.hubbard_energy.is_some());
        let grad = integrals.spinor_gradient(&state).unwrap();
        let hub_term = grad
            .terms
            .iter()
            .find(|(name, _)| *name == "hubbard/projection")
            .expect("spinor +U gradient must record hubbard/projection")
            .1
            .as_slice()[5];
        assert!(
            hub_term.abs() > 1e-6,
            "{label}: +U force term too small ({hub_term:.3e})"
        );
        assert!(
            grad.terms
                .iter()
                .any(|(name, _)| *name == "spin_orbit/projections"),
            "{label}: spin-orbit gradient term must be active"
        );

        let h = 1e-3;
        let total = |dz: f64| {
            let moved = displace(&integrals, dz);
            let st = moved
                .spinor_kohn_sham("lda", electrons, &options())
                .unwrap();
            assert!(st.converged);
            st.electronic_energy + moved.nuclear
        };
        let (e_plus, e_minus) = (total(h), total(-h));
        let fd_grad = (e_plus - e_minus) / (2.0 * h);
        let analytic_grad = grad.total.as_slice()[5];
        let err = (analytic_grad - fd_grad).abs();
        assert!(
            err < 2e-5,
            "{label}: spinor +U analytic dE/dR = {analytic_grad:.8e} vs FD {fd_grad:.8e} (diff {err:.3e})"
        );
    }
}

#[test]
fn orthonormal_projector_filled_shell_parity_and_analytic_forces() {
    use mandacaru_math::{Geometry, LengthUnit};
    use mandacaru_molecular::paw::Arrays;
    let Some(root_os) = std::env::var_os("MANDACARU_PAW_PATH") else {
        return;
    };
    let root = std::path::PathBuf::from(root_os);
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let electrons = (dataset::read(&ctx, "lda-sr", "Cu").valence_charge
        + dataset::read(&ctx, "lda-sr", "H").valence_charge)
        .round() as usize;
    let base_pos = [[7.0, 7.0, 5.62], [7.0, 7.0, 8.38]];
    let file = |set: &str, sym: &str| {
        root.join(set)
            .join(format!("{sym}.parquet"))
            .to_string_lossy()
            .into_owned()
    };
    let build_cuh = |set: &str, spec: &str| -> MolecularIntegrals {
        let extra = vec![("hubbard", serde_json::Value::String(spec.to_string()))];
        molecule_with(
            &ctx,
            &[29, 1],
            &base_pos,
            14.0,
            0.4,
            (
                vec![
                    serde_json::json!({ "file": file(set, "Cu") }),
                    serde_json::json!({ "file": file(set, "H") }),
                ],
                vec![0, 1],
                Arrays::new(),
            ),
            "raw",
            &analytic_shells(&[0, 1, 2]),
            &extra,
        )
    };
    let displace = |base: &MolecularIntegrals, dz: f64| -> MolecularIntegrals {
        let mut pos = base_pos;
        pos[1][2] += dz;
        let geom = Geometry::new(
            base.geometry.numbers().to_vec(),
            pos.to_vec(),
            *base.geometry.cell(),
            base.geometry.pbc(),
            LengthUnit::Bohr,
        )
        .unwrap();
        base.at_geometry(geom).unwrap()
    };
    let opts = ScfOptions {
        max_iterations: 200,
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let pair = [electrons / 2, electrons / 2];

    // 1. Filled-shell occupation: orthonormal reaches n -> 1 (significantly closer to 1 than raw).
    let raw_int = build_cuh(
        "lda-sr",
        r#"{"Cu": {"l": "d", "U": 6.0, "J": 0.0, "projector": "raw"}}"#,
    );
    let ortho_int = build_cuh(
        "lda-sr",
        r#"{"Cu": {"l": "d", "U": 6.0, "J": 0.0, "projector": "orthonormal"}}"#,
    );
    let raw_state = raw_int.kohn_sham("lda", pair, false, &opts).unwrap();
    let ortho_state = ortho_int.kohn_sham("lda", pair, false, &opts).unwrap();
    assert!(raw_state.converged && ortho_state.converged);
    let raw_occ = raw_state.hubbard.as_ref().unwrap()[0].trace[0] / 5.0;
    let ortho_occ = ortho_state.hubbard.as_ref().unwrap()[0].trace[0] / 5.0;
    println!("CuH molecule: raw occ/orb = {raw_occ:.6}, ortho occ/orb = {ortho_occ:.6}");
    assert!(
        (1.0 - ortho_occ).abs() < 0.2 * (1.0 - raw_occ).abs(),
        "orthonormal filled-shell occ ({ortho_occ:.6}) must be much closer to 1 than raw ({raw_occ:.6})"
    );
    assert!(
        ortho_occ > 0.95 && ortho_occ <= 1.0 + 1e-10,
        "orthonormal filled-shell occ must approach 1.0, got {ortho_occ:.6}"
    );
    assert!(
        ortho_state.hubbard.as_ref().unwrap()[0].projector
            == mandacaru_models::hubbard::Projector::Orthonormal
    );

    // 2. Collinear vs spinor parity (< 1e-12) for orthonormal projector (zero SOC on lda-sr).
    let spinor_state = ortho_int.spinor_kohn_sham("lda", electrons, &opts).unwrap();
    assert!(spinor_state.converged);
    let e_diff = (spinor_state.electronic_energy - ortho_state.electronic_energy).abs();
    assert!(
        e_diff < 1e-12,
        "collinear vs spinor orthonormal energy parity: {e_diff:.3e}"
    );
    let occ_diff = (spinor_state.hubbard.as_ref().unwrap()[0].trace[0]
        - ortho_state.hubbard.as_ref().unwrap()[0].trace[0])
        .abs();
    assert!(
        occ_diff < 1e-12,
        "collinear vs spinor orthonormal occupation parity: {occ_diff:.3e}"
    );

    // 3. Analytic molecular force vs central FD (< 1e-6 Ha/Bohr) for collinear orthonormal.
    let grad = ortho_int.gradient(&ortho_state).unwrap();
    let h = 2e-4;
    let total = |dz: f64| {
        let moved = displace(&ortho_int, dz);
        let st = moved.kohn_sham("lda", pair, false, &opts).unwrap();
        assert!(st.converged);
        st.electronic_energy + moved.nuclear
    };
    let fd_grad = (total(h) - total(-h)) / (2.0 * h);
    let analytic_grad = grad.total.as_slice()[5];
    let force_err = (analytic_grad - fd_grad).abs();
    println!(
        "CuH molecule ortho force: analytic = {analytic_grad:.10e}, fd = {fd_grad:.10e}, diff = {force_err:.3e}"
    );
    assert!(
        force_err < 1e-6,
        "collinear orthonormal force dE/dR = {analytic_grad:.8e} vs FD {fd_grad:.8e} (diff {force_err:.3e})"
    );

    // 4. Spinor analytic force parity with collinear (< 1e-10) for orthonormal projector.
    let spinor_grad = ortho_int.spinor_gradient(&spinor_state).unwrap();
    let spinor_force_diff = (spinor_grad.total.as_slice()[5] - analytic_grad).abs();
    println!("CuH molecule spinor vs collinear ortho force diff = {spinor_force_diff:.3e}");
    assert!(
        spinor_force_diff < 1e-10,
        "spinor vs collinear orthonormal force parity: {spinor_force_diff:.3e}"
    );
}

#[test]
fn float32_molecular_dft_plus_u_scf_and_forces_match_float64_and_fd() {
    use mandacaru_math::{storage::Precision, Geometry, LengthUnit};
    use mandacaru_molecular::paw::Arrays;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let electrons = (dataset::read(&ctx, "lda-sr", "Cu").valence_charge
        + dataset::read(&ctx, "lda-sr", "H").valence_charge)
        .round() as usize;
    let base_pos = [[7.0, 7.0, 5.62], [7.0, 7.0, 8.38]];
    let file = |sym: &str| {
        root.join("lda-sr")
            .join(format!("{sym}.parquet"))
            .to_string_lossy()
            .into_owned()
    };
    let build_cuh = |spec: &str, precision: Precision| -> MolecularIntegrals {
        let extra = vec![("hubbard", serde_json::Value::String(spec.to_string()))];
        molecule_with_precision(
            &ctx,
            &[29, 1],
            &base_pos,
            14.0,
            0.4,
            (
                vec![
                    serde_json::json!({ "file": file("Cu") }),
                    serde_json::json!({ "file": file("H") }),
                ],
                vec![0, 1],
                Arrays::new(),
            ),
            "raw",
            &analytic_shells(&[0, 1, 2]),
            &extra,
            precision,
        )
    };
    let opts = ScfOptions {
        max_iterations: 200,
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let pair = [electrons / 2, electrons / 2];

    for (label, spec) in [
        (
            "dudarev",
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "dudarev"}}"#,
        ),
        (
            "liechtenstein",
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "liechtenstein"}}"#,
        ),
        (
            "amf",
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "amf"}}"#,
        ),
        (
            "orthonormal",
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.0, "projector": "orthonormal"}}"#,
        ),
    ] {
        let m64 = build_cuh(spec, Precision::Float64);
        let m32 = build_cuh(spec, Precision::Float32);
        let s64 = m64.kohn_sham("lda", pair, false, &opts).unwrap();
        let s32 = m32.kohn_sham("lda", pair, false, &opts).unwrap();
        assert!(s64.converged && s32.converged, "{label} did not converge");
        let e64 = s64.electronic_energy + m64.nuclear;
        let e32 = s32.electronic_energy + m32.nuclear;
        let de = (e32 - e64).abs();
        assert!(de < 1e-5, "{label} |dE| = {de:.3e} Ha");

        let g64 = m64.gradient(&s64).unwrap();
        let g32 = m32.gradient(&s32).unwrap();
        let df = (g32.total.as_slice()[5] - g64.total.as_slice()[5]).abs();
        assert!(df < 1e-4, "{label} |dF| = {df:.3e} Ha/Bohr");

        if label == "dudarev" {
            let h = 2e-3;
            let displace = |dz: f64| {
                let mut pos = base_pos;
                pos[1][2] += dz;
                let geom = Geometry::new(
                    m32.geometry.numbers().to_vec(),
                    pos.to_vec(),
                    *m32.geometry.cell(),
                    m32.geometry.pbc(),
                    LengthUnit::Bohr,
                )
                .unwrap();
                let moved = m32.at_geometry(geom).unwrap();
                let st = moved.kohn_sham("lda", pair, false, &opts).unwrap();
                st.electronic_energy + moved.nuclear
            };
            let fd = (displace(h) - displace(-h)) / (2.0 * h);
            let fd_err = (g32.total.as_slice()[5] - fd).abs();
            assert!(
                fd_err < 5e-4,
                "float32 dudarev |F - FD| = {fd_err:.3e} Ha/Bohr"
            );
        }
    }
}
