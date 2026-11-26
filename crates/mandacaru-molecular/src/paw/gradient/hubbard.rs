//! The DFT+U term of the gradient: the dependence of the Hubbard energy on the geometry
//! through the shell projections.
//!
//! The shell occupation is `n^s = q^T P^s q` with `P^s = sum_{i in s} a_i a_i^T` the density of the
//! atomic-orbital coefficients and `q[mu, m] = sum_p C[mu, p] w_p` the projection of the basis on
//! the shell's projectors (`w_p` the weight of the partial wave of `p`). At fixed `P` only `C`
//! moves, so `dE_U / dC` is a matrix `Gamma` and the force is its contraction with the projection
//! derivatives like every other term of this module. The Loewdin factor and the response of the
//! orbitals are in the overlap term `-tr[W dS]` (`W` carries the +U Fock matrix) and in
//! stationarity, as for every other energy term.
use super::{super::hubbard::shell_projectors, projections, Occupied};
use crate::MolecularIntegrals;
use mandacaru_math::{Result, C64};
use nalgebra::{DMatrix, DVector};

/// `Pi[atom][orbital] = dE_U / d(C^T a_i)` of the occupied orbitals, or `None` for a molecule
/// without +U. `unrestricted` tells whether the state has two spin channels: an unrestricted
/// state with no beta electron still has a beta channel the energy sees. This is the bilinear
/// form of [`add_bilinear`] resolved on the orbitals (`D_s = sum_i weight_i a_i a_i^T`, so
/// `F a`-contractions become `2 weight_i (V_s x_i)`): the per-orbital pipeline contracts `o`
/// orbitals where the AO form would contract all `m` basis functions.
pub(super) fn derivatives(
    setup: &super::Setup,
    integrals: &MolecularIntegrals,
    occupied: &[Occupied],
    projected: &[Vec<DVector<f64>>],
    unrestricted: bool,
) -> Result<Option<Vec<Vec<DVector<f64>>>>> {
    let Some(hubbard) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.hubbard.as_ref())
    else {
        return Ok(None);
    };
    let spins = if unrestricted { 2 } else { 1 };
    let mut pi: Vec<Vec<DVector<f64>>> = setup
        .atoms
        .iter()
        .map(|&s| vec![DVector::zeros(setup.species_terms[s].projectors.len()); occupied.len()])
        .collect();
    for shell in &hubbard.shells {
        let terms = &setup.species_terms[setup.atoms[shell.atom]];
        let map = shell_projectors(terms, shell.l, &shell.weights);
        let size = shell.size();
        // `x_i = q^T a_i`, the orbital's amplitude on the shell.
        let amplitudes: Vec<DVector<f64>> = projected[shell.atom]
            .iter()
            .map(|c| {
                let mut x = DVector::zeros(size);
                for &(p, m, w) in &map {
                    x[m] += w * c[p];
                }
                x
            })
            .collect();
        // An orbital's density role (`weight != 0`) builds the per-spin `n` with its weight per
        // spin channel: the state's own orbitals carry the degeneracy (one, so `n = sum x x^T`),
        // the signed pseudo-orbitals of a general density (an excited state's `D +- P`) their
        // eigenvalue.
        let degeneracy = if unrestricted { 1. } else { 2. };
        let mut n = vec![DMatrix::<f64>::zeros(size, size); spins];
        for (o, x) in occupied.iter().zip(&amplitudes) {
            if o.weight != 0. {
                n[o.spin] += x * x.transpose() * (o.weight / degeneracy);
            }
        }
        let (_, potentials) = hubbard.shell_response(&integrals.context, shell, &n)?;
        for (i, (o, x)) in occupied.iter().zip(&amplitudes).enumerate() {
            // `dE = sum_s tr[V^s dn^s]` and `dn = dq^T a a^T q + h.c.` give `2 weight w_p (V x)_m`.
            let field = &potentials[o.spin] * x;
            for &(p, m, w) in &map {
                pi[shell.atom][i][p] += 2. * o.weight * w * field[m];
            }
        }
    }
    Ok(Some(pi))
}

/// The geometry derivative of `d^2 E_U / dt^2` along the imaginary Hermitian direction
/// `D + t i A` of the antisymmetric raw-AO spin matrices `a` (alpha and beta), at fixed `a`, three
/// per atom; `None` for a molecule without +U. With `q` the shell's raw-AO projection
/// (`MolecularHubbardShell::q_ao`), the occupation change is `i q^T A_s q` and the potential change
/// `i v_s` (`MolecularHubbard::shell_linear`, exact: the energy is quadratic in `n`), so
/// `d^2 E_U / dt^2 = -sum_s tr[v_s q^T A_s q]`, whose derivative at fixed `A` is
/// `-4 sum_s tr[v_s q^T A_s dq]` (the antisymmetry of `A_s` and `v_s` makes the two factors of
/// `q` equal). `dq` is the derivative of the projections, contracted like every other term of
/// this module, with the basis functions themselves as the orbitals.
pub fn imaginary_force(
    setup: &super::Setup,
    integrals: &MolecularIntegrals,
    a: [&DMatrix<f64>; 2],
) -> Result<Option<Vec<f64>>> {
    let Some(hubbard) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.hubbard.as_ref())
    else {
        return Ok(None);
    };
    let mut gamma = zero_gamma(setup, integrals.m());
    for shell in &hubbard.shells {
        let terms = &setup.species_terms[setup.atoms[shell.atom]];
        let map = shell_projectors(terms, shell.l, &shell.weights);
        let q = &shell.q_ao;
        let changes: Vec<DMatrix<C64>> = a
            .iter()
            .map(|a| (q.transpose() * *a * q).map(|v| C64::new(0., v)))
            .collect();
        let potentials = hubbard.shell_linear(&integrals.context, shell, &changes)?;
        // The direction `i A_s` and its potential `v_s` (imaginary), one block per spin; the
        // second derivative counts both factors of `q`, twice the first-derivative form.
        let directions: Vec<DMatrix<C64>> = a.iter().map(|a| a.map(|v| C64::new(0., v))).collect();
        let pairs: Vec<(&DMatrix<C64>, &DMatrix<C64>)> =
            directions.iter().zip(&potentials).collect();
        let q = q.map(|v| C64::new(v, 0.));
        add_bilinear(&mut gamma[shell.atom], &map, &q, &pairs, 4.);
    }
    contract_gamma(setup, integrals, &gamma)
}

/// `gamma[atom][mu][p] = dE / d<p|chi_mu>`, zero, for `functions` basis functions.
fn zero_gamma(setup: &super::Setup, functions: usize) -> Vec<Vec<DVector<f64>>> {
    setup
        .atoms
        .iter()
        .map(|&s| vec![DVector::zeros(setup.species_terms[s].projectors.len()); functions])
        .collect()
}

/// The general bilinear +U nuclear term, written once for every spin form (REFACTOR P5). The
/// energy depends on the projections `q` (`ao x shell`) only through the occupation blocks
/// `n_st = q^T D_ts q`, so at fixed `D` its explicit derivative is
/// `dE_U = sum_{s,t} tr[V_st dn_st] = Re sum_{s,t} tr[V_st (dq^T D_ts q + q^T D_ts dq)]` and
/// `dE_U / d<p|chi_mu> = w_p F[mu, m]` with `F = scale Re sum_{s,t} D_ts q V_st`: `scale` is 2
/// for a first derivative (the two factors of `q` are equal) and 4 for the second derivative
/// along a direction. `pairs` lists `(D_ts, V_st)`: one per spin of a collinear state, the four
/// blocks of a spinor. Adds `w_p F` into the shell atom's `gamma`.
fn add_bilinear(
    gamma: &mut [DVector<f64>],
    map: &[(usize, usize, f64)],
    q: &DMatrix<C64>,
    pairs: &[(&DMatrix<C64>, &DMatrix<C64>)],
    scale: f64,
) {
    let (ao, size) = (q.nrows(), q.ncols());
    let mut field = DMatrix::<f64>::zeros(ao, size);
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
            gamma[mu][p] += w * field[(mu, k)];
        }
    }
}

/// The DFT+U nuclear gradient `dE_U / dR` at fixed AO spinor density `d_ao` (`2*ao x 2*ao`),
/// three components per atom; `None` for a molecule without DFT+U.
pub fn spinor_force(
    setup: &super::Setup,
    integrals: &MolecularIntegrals,
    d_ao: &DMatrix<C64>,
) -> Result<Option<Vec<f64>>> {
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
    let mut gamma = zero_gamma(setup, ao);
    for shell in &hubbard.shells {
        let terms = &setup.species_terms[setup.atoms[shell.atom]];
        let map = shell_projectors(terms, shell.l, &shell.weights);
        let q = shell.q_ao.map(|v| C64::new(v, 0.));
        let d_blocks: [DMatrix<C64>; 4] = std::array::from_fn(|k| {
            let (s, t) = (k / 2, k % 2);
            d_ao.view((s * ao, t * ao), (ao, ao)).into_owned()
        });
        let n_blocks: [DMatrix<C64>; 4] =
            std::array::from_fn(|k| q.transpose() * &d_blocks[k] * &q);
        let eval = hubbard.spinor_shell_response(&integrals.context, shell, &n_blocks)?;
        let size = shell.size();
        let side = 2 * size;
        let v_slice = eval.potential.as_slice();
        // `V_st` of the four spin blocks, paired with `D_ts`.
        let v_blocks: Vec<((usize, usize), DMatrix<C64>)> = (0..2)
            .flat_map(|s| (0..2).map(move |t| (s, t)))
            .map(|(s, t)| {
                let v = DMatrix::from_fn(size, size, |a, b| {
                    v_slice[(s * size + a) * side + t * size + b]
                });
                ((s, t), v)
            })
            .collect();
        let pairs: Vec<(&DMatrix<C64>, &DMatrix<C64>)> = v_blocks
            .iter()
            .map(|((s, t), v)| (&d_blocks[t * 2 + s], v))
            .collect();
        add_bilinear(&mut gamma[shell.atom], &map, &q, &pairs, 2.);
    }
    contract_gamma(setup, integrals, &gamma)
}

fn contract_gamma(
    setup: &super::Setup,
    integrals: &MolecularIntegrals,
    gamma: &[Vec<DVector<f64>>],
) -> Result<Option<Vec<f64>>> {
    let m = integrals.m();
    let basis: Vec<Occupied> = (0..m)
        .map(|mu| Occupied {
            spin: 0,
            weight: 0.,
            energy: 0.,
            w_weight: 0.,
            ao: (0..m).map(|nu| if nu == mu { 1. } else { 0. }).collect(),
        })
        .collect();
    let samples = projections::derivative_samples(setup, integrals)?;
    Ok(Some(projections::force(integrals, &basis, &samples, gamma)))
}
