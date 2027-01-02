//! Shared post-SCF diagnostics (scaled-ZORA eigenvalues/correction and Mulliken charges/spin)
//! backed by BLAS `cx_mul`, shared across molecular, periodic NAO, and periodic PAW-NAO solvers.
use crate::real::MolecularReal;
use crate::scf::linalg::{cx_mul, CxMat};

/// Evaluates scaled-ZORA orbital eigenvalues `eps_i / (1 + x_i)` and energy correction
/// `-sum_{b, i} w_k f_{b,i} eps_{b,i} x_{b,i} / (1 + x_{b,i})` where
/// `x_{b,i} = Re(c_{b,i}^+ W_k c_{b,i})`.
///
/// Computes `W_k * C_b` via BLAS `cx_mul` instead of `O(m^3)` per-column scalar loops.
pub(crate) fn scaled_zora_from_blocks<R: MolecularReal>(
    operators: &[CxMat<R>],
    coefficients: &[CxMat<R>],
    eigenvalues: &[Vec<R>],
    occupations: &[Vec<R>],
    k_weights: &[f64],
) -> (Vec<Vec<f64>>, f64) {
    let nk = operators.len();
    let mut correction = R::ZERO;
    let mut levels = Vec::with_capacity(eigenvalues.len());
    for (b, values) in eigenvalues.iter().enumerate() {
        let k = b % nk;
        let weight = R::constant(k_weights[k]);
        let c = &coefficients[b];
        let wc = cx_mul(&operators[k], c);
        let m = c.nrows();
        let mut shifted = Vec::with_capacity(values.len());
        for (i, &e) in values.iter().enumerate() {
            let mut x = R::ZERO;
            for r in 0..m {
                let cv = c[(r, i)];
                let wv = wc[(r, i)];
                x += cv.re * wv.re + cv.im * wv.im;
            }
            shifted.push((e / (R::ONE + x)).report());
            correction -= weight * occupations[b][i] * e * x / (R::ONE + x);
        }
        levels.push(shifted);
    }
    (levels, correction.report())
}

/// Computes Mulliken atomic charges (`Z_a - gross_a`) and spin populations (`gross_up - gross_dn`,
/// empty for `channels == 1`) from Bloch/molecular orbital blocks using BLAS `S_k * C_b`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mulliken_from_orbitals<R: MolecularReal>(
    overlaps: &[CxMat<R>],
    coefficients: &[CxMat<R>],
    occupations: &[Vec<R>],
    k_weights: &[f64],
    channels: usize,
    function_atom: &[usize],
    nuclear_charges: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nk = overlaps.len();
    let n_atoms = nuclear_charges.len();
    let mut charges = nuclear_charges.to_vec();
    let mut spin = if channels == 2 {
        vec![0.0_f64; n_atoms]
    } else {
        vec![]
    };
    let eps = R::constant(1e-14);
    for b in 0..coefficients.len() {
        let k = b % nk;
        let ch = b / nk;
        let wk = k_weights[k];
        let sign = if ch == 0 { 1.0 } else { -1.0 };
        let c = &coefficients[b];
        let occ = &occupations[b];
        let m = c.nrows();
        let sc = cx_mul(&overlaps[k], c);
        for (i, &f) in occ.iter().enumerate() {
            if f.mag() <= eps {
                continue;
            }
            let wf = wk * f.report();
            for mu in 0..m {
                let cv = c[(mu, i)];
                let sv = sc[(mu, i)];
                let gross = wf * (cv.re * sv.re + cv.im * sv.im).report();
                let atom = function_atom[mu];
                charges[atom] -= gross;
                if channels == 2 {
                    spin[atom] += sign * gross;
                }
            }
        }
    }
    (charges, spin)
}
