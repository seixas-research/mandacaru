//! The DFT+U term of the gradient: the dependence of the Hubbard energy on the geometry
//! through the shell projections (and, for `projector="orthonormal"`, through the shell overlap
//! Gram metric `M = q_ao^T S^-1 q_ao` via the exact Fréchet derivative of `M^{-1/2}`).
//!
//! For `projector="raw"`, the shell occupation is `n^s = q^T P^s q` with `P^s = sum_{i in s} a_i a_i^T`
//! and `q[mu, m] = sum_p C[mu, p] w_p`. At fixed `P` only `C` moves, so `dE_U / dC` is a matrix
//! `Gamma` contracted with the projection derivatives.
//!
//! For `projector="orthonormal"`, `q_tilde = q M^{-1/2}` with `M = q^T S^-1 q`, so:
//! `dE_U = 2 Re tr[(M^{-1/2} V M^{-1/2}) q^T D dq] - 2 Re tr[K q^T S^-1 dq] + Re tr[(S^-1 q K q^T S^-1) dS]`
//! where `K = L_M(B)` is the exact eigenbasis Fréchet derivative of `M^{-1/2}` applied to
//! `B = A + A^dagger`, `A = sum V n M^{1/2}`.
//!
//! Everything that runs over the basis or the orbitals is in the calculation's scalar `R`. The
//! shell response of the model (`MolecularHubbard::shell_response`, the metric and its Fréchet
//! derivative) is the shell algebra of the setup, in float64 over matrices of the shell's own size
//! (`2 l + 1`); it is entered with the shell occupations widened and left with its potentials and
//! kernels rounded once, as the energy's own shell evaluation does.
use super::{super::hubbard::shell_projectors, projections, Occupied};
use crate::{real::MolecularReal, MolecularIntegrals};
use mandacaru_math::{Result, C64};
use mandacaru_paw::shell::RealOrthonormalMetric;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

/// `m` widened exactly into float64, for the shell algebra.
fn wide<R: MolecularReal>(m: &DMatrix<R>) -> DMatrix<f64> {
    m.map(|v| v.report())
}
/// A complex shell matrix of the scalar widened exactly into float64.
fn wide_complex<R: MolecularReal>(m: &DMatrix<Complex<R>>) -> DMatrix<C64> {
    m.map(|v| C64::new(v.re.report(), v.im.report()))
}
/// A float64 complex shell matrix rounded once into the scalar.
fn narrow_complex<R: MolecularReal>(m: &DMatrix<C64>) -> DMatrix<Complex<R>> {
    m.map(|v| Complex::new(R::constant(v.re), R::constant(v.im)))
}
/// A real table of the setup (float64) as a complex matrix of the scalar.
fn real_complex<R: MolecularReal>(m: &DMatrix<f64>) -> DMatrix<Complex<R>> {
    m.map(|v| Complex::new(R::constant(v), R::ZERO))
}

/// The basis functions as unit orbitals of zero weight, to contract a matrix `Gamma` with the
/// projection derivatives.
pub(super) fn unit_basis<R: MolecularReal>(m: usize) -> Vec<Occupied<R>> {
    (0..m)
        .map(|mu| Occupied {
            spin: 0,
            weight: R::ZERO,
            energy: R::ZERO,
            w_weight: R::ZERO,
            ao: (0..m)
                .map(|nu| if nu == mu { R::ONE } else { R::ZERO })
                .collect(),
        })
        .collect()
}

/// Adds the exact `projector="orthonormal"` metric derivative
/// `-tr[K dM] = -2 tr[K q_ao^T S^-1 dq_ao] + tr[(S^-1 q_ao K q_ao^T S^-1) dS]`
/// for all shells in `shell_ks` (`(atom, projector_map, q_ao, K)`) into `out`.
fn add_metric_force<R: MolecularReal>(
    setup: &super::Setup,
    integrals: &MolecularIntegrals<R>,
    samples: &[[DMatrix<R>; 3]],
    shell_ks: &[(usize, Vec<(usize, usize, f64)>, &DMatrix<f64>, DMatrix<f64>)],
    out: &mut [R],
) -> Result<()> {
    if shell_ks.is_empty() {
        return Ok(());
    }
    let m = integrals.m();
    let s_inv = &integrals.lowdin * integrals.lowdin.transpose();
    let mut gamma = zero_gamma::<R>(setup, m);
    let mut dw_orbitals: Vec<Occupied<R>> = Vec::new();

    for (atom, map, q_ao, k_mat) in shell_ks {
        let y = &s_inv * q_ao.map(R::constant);
        // Piece 2a: -2 tr[K q_ao^T S^-1 dq_ao] -> field = -2 S^-1 q_ao K.
        let field = &y * k_mat.map(R::constant) * R::constant(-2.0);
        for mu in 0..m {
            for &(p, col, w) in map {
                gamma[*atom][mu][p] += R::constant(w) * field[(mu, col)];
            }
        }
        // Piece 2b: +tr[(S^-1 q_ao K q_ao^T S^-1) dS] = +sum_r kappa_r z_r^T dS z_r, z_r = Y u_r.
        let (k_vals, k_vecs) = mandacaru_math::linalg::real_eigen(k_mat.clone())?;
        for (r, &kappa) in k_vals.iter().enumerate() {
            if kappa.abs() <= 1e-18 {
                continue;
            }
            let z = &y * k_vecs.column(r).map(R::constant);
            dw_orbitals.push(Occupied {
                spin: 0,
                weight: R::constant(kappa),
                energy: R::ZERO,
                w_weight: R::ZERO,
                ao: z.iter().copied().collect(),
            });
        }
    }

    // Contract Piece 2a with projection derivatives.
    let basis = unit_basis::<R>(m);
    let grad_2a = projections::force(integrals, &basis, samples, &gamma);
    for (dst, src) in out.iter_mut().zip(&grad_2a) {
        *dst += *src;
    }

    if !dw_orbitals.is_empty() {
        // Piece 2b (grid overlap derivative).
        let psi = integrals.on_grid(&dw_orbitals)?;
        let pts = crate::paw_forces::grid::points(integrals)?;
        let grad_2b_grid = crate::paw_forces::grid::contract(
            integrals,
            &dw_orbitals,
            pts.as_slice(),
            psi.as_slice(),
        );
        for (dst, src) in out.iter_mut().zip(&grad_2b_grid) {
            *dst += *src;
        }
        // Piece 2b (PAW augmentation overlap derivative).
        let (_, proj) = projections::project(setup, integrals, &dw_orbitals)?;
        let mut pi_ov: Vec<Vec<DVector<R>>> = Vec::with_capacity(setup.atoms.len());
        for (atom, &s) in setup.atoms.iter().enumerate() {
            let terms = &setup.species_terms[s];
            let ov = ((&terms.overlap + terms.overlap.transpose()) * 0.5).map(R::constant);
            let atom_pi = dw_orbitals
                .iter()
                .enumerate()
                .map(|(r, o)| (&ov * &proj[atom][r]) * (R::constant(2.0) * o.weight))
                .collect();
            pi_ov.push(atom_pi);
        }
        let grad_2b_aug = projections::force(integrals, &dw_orbitals, samples, &pi_ov);
        for (dst, src) in out.iter_mut().zip(&grad_2b_aug) {
            *dst += *src;
        }
    }

    Ok(())
}

/// Collinear DFT+U nuclear gradient (`hubbard/projection`), or `None` for a molecule without +U.
/// For `projector="raw"`, this contracts `Pi[atom][orbital]` directly; for `projector="orthonormal"`,
/// it adds the exact metric-derivative terms (`-2 tr[K q^T S^-1 dq] + tr[(S^-1 q K q^T S^-1) dS]`).
pub(super) fn collinear_force<R: MolecularReal>(
    setup: &super::Setup,
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
    projected: &[Vec<DVector<R>>],
    samples: &[[DMatrix<R>; 3]],
    unrestricted: bool,
) -> Result<Option<Vec<R>>> {
    let Some(hubbard) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.hubbard.as_ref())
    else {
        return Ok(None);
    };
    let spins = if unrestricted { 2 } else { 1 };
    let degeneracy = R::constant(if unrestricted { 1. } else { 2. });
    let mut pi: Vec<Vec<DVector<R>>> = setup
        .atoms
        .iter()
        .map(|&s| vec![DVector::zeros(setup.species_terms[s].projectors.len()); occupied.len()])
        .collect();
    let mut shell_ks: Vec<(usize, Vec<(usize, usize, f64)>, &DMatrix<f64>, DMatrix<f64>)> =
        Vec::new();

    for shell in &hubbard.shells {
        let terms = &setup.species_terms[setup.atoms[shell.atom]];
        let map = shell_projectors(terms, shell.l, &shell.weights);
        let size = shell.size();
        // Raw amplitudes `x_i = q_ao^T a_i`.
        let raw_amplitudes: Vec<DVector<R>> = projected[shell.atom]
            .iter()
            .map(|c| {
                let mut x = DVector::zeros(size);
                for &(p, m, w) in &map {
                    x[m] += R::constant(w) * c[p];
                }
                x
            })
            .collect();
        let amplitudes: Vec<DVector<R>> = match &shell.metric {
            None => raw_amplitudes.clone(),
            Some(metric) => {
                let inv_sqrt = metric.inv_sqrt.map(R::constant);
                raw_amplitudes.iter().map(|x| &inv_sqrt * x).collect()
            }
        };
        let mut n = vec![DMatrix::<R>::zeros(size, size); spins];
        for (o, x) in occupied.iter().zip(&amplitudes) {
            if o.weight != R::ZERO {
                n[o.spin] += x * x.transpose() * (o.weight / degeneracy);
            }
        }
        let n: Vec<DMatrix<f64>> = n.iter().map(wide).collect();
        let (_, potentials) = hubbard.shell_response(&integrals.context, shell, &n)?;
        let eff_potentials: Vec<DMatrix<R>> = match &shell.metric {
            None => potentials.iter().map(|v| v.map(R::constant)).collect(),
            Some(metric) => potentials
                .iter()
                .map(|v| (&metric.inv_sqrt * v * &metric.inv_sqrt).map(R::constant))
                .collect(),
        };
        for (i, (o, x_raw)) in occupied.iter().zip(&raw_amplitudes).enumerate() {
            let field = &eff_potentials[o.spin] * x_raw;
            for &(p, m, w) in &map {
                pi[shell.atom][i][p] += R::constant(2.) * o.weight * R::constant(w) * field[m];
            }
        }
        if let Some(metric) = &shell.metric {
            let mut a_mat = DMatrix::<f64>::zeros(size, size);
            for (v, ns) in potentials.iter().zip(&n) {
                a_mat += v * ns * &metric.sqrt * degeneracy.report();
            }
            let b_mat = &a_mat + a_mat.transpose();
            let k_mat = metric.frechet_inv_sqrt(&b_mat);
            shell_ks.push((shell.atom, map, &shell.q_ao, k_mat));
        }
    }

    let mut grad = projections::force(integrals, occupied, samples, &pi);
    add_metric_force(setup, integrals, samples, &shell_ks, &mut grad)?;
    Ok(Some(grad))
}

/// The geometry derivative of `d^2 E_U / dt^2` along the imaginary Hermitian direction
/// `D + t i A` of the antisymmetric raw-AO spin matrices `a` (alpha and beta), at fixed `a`, three
/// per atom; `None` for a molecule without +U.
pub fn imaginary_force<R: MolecularReal>(
    setup: &super::Setup,
    integrals: &MolecularIntegrals<R>,
    a: [&DMatrix<R>; 2],
) -> Result<Option<Vec<R>>> {
    let Some(hubbard) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.hubbard.as_ref())
    else {
        return Ok(None);
    };
    let mut gamma = zero_gamma::<R>(setup, integrals.m());
    let mut shell_ks: Vec<(usize, Vec<(usize, usize, f64)>, &DMatrix<f64>, DMatrix<f64>)> =
        Vec::new();
    for shell in &hubbard.shells {
        let terms = &setup.species_terms[setup.atoms[shell.atom]];
        let map = shell_projectors(terms, shell.l, &shell.weights);
        let q_eff = match &shell.metric {
            None => shell.q_ao.clone(),
            Some(metric) => &shell.q_ao * &metric.inv_sqrt,
        };
        let q_eff_r = q_eff.map(R::constant);
        let changes: Vec<DMatrix<C64>> = a
            .iter()
            .map(|a| {
                let mut change = q_eff_r.transpose() * *a * &q_eff_r;
                // `q^T a q` of an antisymmetric `a` is antisymmetric; its float32 rounding (a
                // diagonal of a few roundings) would fail the float64 Hermitian test of `i q^T a
                // q` once widened, so its antisymmetric part is taken, which drops only
                // rounding. Float64 keeps the product as it is.
                if R::TOLERANCE_UNIT > R::ZERO {
                    change = (&change - change.transpose()) * R::constant(0.5);
                }
                change.map(|v| C64::new(0., v.report()))
            })
            .collect();
        let potentials = hubbard.shell_linear(&integrals.context, shell, &changes)?;
        let eff_potentials: Vec<DMatrix<C64>> = match &shell.metric {
            None => potentials.clone(),
            Some(metric) => {
                let inv = metric.inv_sqrt.map(|v| C64::new(v, 0.));
                potentials.iter().map(|v| &inv * v * &inv).collect()
            }
        };
        let eff_potentials: Vec<DMatrix<Complex<R>>> =
            eff_potentials.iter().map(narrow_complex).collect();
        let directions: Vec<DMatrix<Complex<R>>> = a
            .iter()
            .map(|a| a.map(|v| Complex::new(R::ZERO, v)))
            .collect();
        let pairs: Vec<(&DMatrix<Complex<R>>, &DMatrix<Complex<R>>)> =
            directions.iter().zip(&eff_potentials).collect();
        let q_raw = real_complex::<R>(&shell.q_ao);
        add_bilinear(
            &mut gamma[shell.atom],
            &map,
            &q_raw,
            &pairs,
            R::constant(4.),
        );
        if let Some(metric) = &shell.metric {
            let k_mat = imaginary_metric_kernel(metric, &potentials, &changes);
            shell_ks.push((shell.atom, map, &shell.q_ao, k_mat));
        }
    }
    let samples = projections::derivative_samples(setup, integrals)?;
    let mut grad = contract_gamma_with_samples(integrals, &samples, &gamma);
    add_metric_force(setup, integrals, &samples, &shell_ks, &mut grad)?;
    Ok(Some(grad))
}

fn imaginary_metric_kernel(
    metric: &RealOrthonormalMetric,
    potentials: &[DMatrix<C64>],
    changes: &[DMatrix<C64>],
) -> DMatrix<f64> {
    let size = metric.eigenvalues.len();
    let sqrt_c = metric.sqrt.map(|v| C64::new(v, 0.));
    let mut a_mat = DMatrix::<f64>::zeros(size, size);
    for (v, dn) in potentials.iter().zip(changes) {
        let prod = v * dn * &sqrt_c;
        for r in 0..size {
            for c in 0..size {
                a_mat[(r, c)] += prod[(r, c)].re;
            }
        }
    }
    let b_mat = (&a_mat + a_mat.transpose()) * 2.0;
    metric.frechet_inv_sqrt(&b_mat)
}

/// `gamma[atom][mu][p] = dE / d<p|chi_mu>`, zero, for `functions` basis functions.
fn zero_gamma<R: MolecularReal>(setup: &super::Setup, functions: usize) -> Vec<Vec<DVector<R>>> {
    setup
        .atoms
        .iter()
        .map(|&s| vec![DVector::zeros(setup.species_terms[s].projectors.len()); functions])
        .collect()
}

/// The general bilinear +U nuclear term, written once for every spin form.
fn add_bilinear<R: MolecularReal>(
    gamma: &mut [DVector<R>],
    map: &[(usize, usize, f64)],
    q: &DMatrix<Complex<R>>,
    pairs: &[(&DMatrix<Complex<R>>, &DMatrix<Complex<R>>)],
    scale: R,
) {
    let (ao, size) = (q.nrows(), q.ncols());
    let mut field = DMatrix::<R>::zeros(ao, size);
    for (d, v) in pairs {
        let contrib = *d * q * *v;
        for mu in 0..ao {
            for k in 0..size {
                field[(mu, k)] += scale * contrib[(mu, k)].re;
            }
        }
    }
    for mu in 0..ao {
        for &(p, k, w) in map {
            gamma[mu][p] += R::constant(w) * field[(mu, k)];
        }
    }
}

/// The DFT+U nuclear gradient `dE_U / dR` at fixed AO spinor density `d_ao` (`2*ao x 2*ao`),
/// three components per atom; `None` for a molecule without DFT+U.
pub fn spinor_force<R: MolecularReal>(
    setup: &super::Setup,
    integrals: &MolecularIntegrals<R>,
    d_ao: &DMatrix<Complex<R>>,
) -> Result<Option<Vec<R>>> {
    let Some(hubbard) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.hubbard.as_ref())
    else {
        return Ok(None);
    };
    let ao = setup.basis.orbitals.len();
    if d_ao.shape() != (2 * ao, 2 * ao) {
        return Err(mandacaru_math::Error::Invalid(
            "spinor Hubbard force needs a 2m x 2m AO-frame density".into(),
        ));
    }
    let mut gamma = zero_gamma::<R>(setup, ao);
    let mut shell_ks: Vec<(usize, Vec<(usize, usize, f64)>, &DMatrix<f64>, DMatrix<f64>)> =
        Vec::new();
    for shell in &hubbard.shells {
        let terms = &setup.species_terms[setup.atoms[shell.atom]];
        let map = shell_projectors(terms, shell.l, &shell.weights);
        let q_raw = real_complex::<R>(&shell.q_ao);
        let q_eff = match &shell.metric {
            None => q_raw.clone(),
            Some(metric) => &q_raw * real_complex::<R>(&metric.inv_sqrt),
        };
        let d_blocks: [DMatrix<Complex<R>>; 4] = std::array::from_fn(|k| {
            let (s, t) = (k / 2, k % 2);
            d_ao.view((s * ao, t * ao), (ao, ao)).into_owned()
        });
        let n_blocks: [DMatrix<Complex<R>>; 4] =
            std::array::from_fn(|k| q_eff.transpose() * &d_blocks[k] * &q_eff);
        let n_wide: [DMatrix<C64>; 4] = std::array::from_fn(|k| wide_complex(&n_blocks[k]));
        let eval = hubbard.spinor_shell_response(&integrals.context, shell, &n_wide)?;
        let size = shell.size();
        let side = 2 * size;
        let v_slice = eval.potential.as_slice();
        let inv_c = shell
            .metric
            .as_ref()
            .map(|m| m.inv_sqrt.map(|v| C64::new(v, 0.)));
        let v_wide: Vec<((usize, usize), DMatrix<C64>)> = (0..2)
            .flat_map(|s| (0..2).map(move |t| (s, t)))
            .map(|(s, t)| {
                let v = DMatrix::from_fn(size, size, |a, b| {
                    v_slice[(s * size + a) * side + t * size + b]
                });
                let v_eff = match &inv_c {
                    None => v,
                    Some(inv) => inv * &v * inv,
                };
                ((s, t), v_eff)
            })
            .collect();
        let v_blocks: Vec<((usize, usize), DMatrix<Complex<R>>)> = v_wide
            .iter()
            .map(|(key, v)| (*key, narrow_complex::<R>(v)))
            .collect();
        let pairs: Vec<(&DMatrix<Complex<R>>, &DMatrix<Complex<R>>)> = v_blocks
            .iter()
            .map(|((s, t), v)| (&d_blocks[t * 2 + s], v))
            .collect();
        add_bilinear(
            &mut gamma[shell.atom],
            &map,
            &q_raw,
            &pairs,
            R::constant(2.),
        );
        if let Some(metric) = &shell.metric {
            let sqrt_c = metric.sqrt.map(|v| C64::new(v, 0.));
            let mut a_mat = DMatrix::<f64>::zeros(size, size);
            for s in 0..2 {
                for t in 0..2 {
                    let v = DMatrix::from_fn(size, size, |a, b| {
                        v_slice[(s * size + a) * side + t * size + b]
                    });
                    let prod = &v * &n_wide[t * 2 + s] * &sqrt_c;
                    for r in 0..size {
                        for c in 0..size {
                            a_mat[(r, c)] += prod[(r, c)].re;
                        }
                    }
                }
            }
            let b_mat = &a_mat + a_mat.transpose();
            let k_mat = metric.frechet_inv_sqrt(&b_mat);
            shell_ks.push((shell.atom, map, &shell.q_ao, k_mat));
        }
    }
    let samples = projections::derivative_samples(setup, integrals)?;
    let mut grad = contract_gamma_with_samples(integrals, &samples, &gamma);
    add_metric_force(setup, integrals, &samples, &shell_ks, &mut grad)?;
    Ok(Some(grad))
}

fn contract_gamma_with_samples<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    samples: &[[DMatrix<R>; 3]],
    gamma: &[Vec<DVector<R>>],
) -> Vec<R> {
    let basis = unit_basis::<R>(integrals.m());
    projections::force(integrals, &basis, samples, gamma)
}
