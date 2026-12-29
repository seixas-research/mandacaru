//! Crystal elasticity primitives in Voigt notation:
//! - Symmetric $3\times 3$ strain/stress <-> Voigt 6-vector conversion `(xx, yy, zz, yz, xz, xy)`
//! - Lagrangian ($\mathbf{F} = (\mathbf{I} + 2\boldsymbol{\eta})^{1/2}$) and Eulerian/linear
//!   ($\mathbf{F} = \mathbf{I} + \boldsymbol{\eta}$) cell deformations, plus exact second
//!   Piola–Kirchhoff stress $\mathbf{S} = J \mathbf{F}^{-1} \boldsymbol{\sigma} \mathbf{F}^{-T}$
//! - Exact $6\times 6$ Voigt Bond rotation matrices $M_\sigma(R)$ for any Cartesian rotation
//!   $R \in O(3)$ and projection onto the point-group-invariant stiffness subspace
//! - Automatic minimal independent strain selection for Stress–Strain and Energy–Strain fits
//! - Linear least-squares reconstruction of symmetric $C_{ij}$
//! - Compliance tensor $S = C^{-1}$, Voigt/Reuss/Hill averages ($B, G, E, \nu$, Pugh ratio,
//!   universal anisotropy $A^U$), and Born mechanical stability criteria (exact eigenvalues +
//!   crystal-system algebraic checks).
//!
//! All native calculations use atomic units (Hartree / Bohr³); GPa conversions use exact CODATA
//! 2018 constants from [`mandacaru_math::units`].

use crate::invalid;
use crate::space_group::CrystalSystem;
use mandacaru_math::units::{BOHR_TO_METER, ELEMENTARY_CHARGE_COULOMB, HARTREE_TO_EV};
use mandacaru_math::Result;
use nalgebra::{DMatrix, DVector, Matrix3, Matrix6, SymmetricEigen, Vector6};

/// Conversion factor from Hartree/Bohr³ to GPa (~29421.0157 GPa).
pub const HARTREE_PER_BOHR3_TO_GPA: f64 = HARTREE_TO_EV * ELEMENTARY_CHARGE_COULOMB
    / (BOHR_TO_METER * BOHR_TO_METER * BOHR_TO_METER)
    * 1e-9;

/// Voigt pair index mapping: `0=xx, 1=yy, 2=zz, 3=yz, 4=xz, 5=xy`.
pub const VOIGT_PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// Strain definition used to deform the crystal lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrainConvention {
    /// Exact Lagrangian finite strain: $\mathbf{F} = (\mathbf{I} + 2\boldsymbol{\eta})^{1/2}$
    /// so $\frac{1}{2}(\mathbf{F}^T\mathbf{F} - \mathbf{I}) = \boldsymbol{\eta}$ exactly, and
    /// Cauchy stress is converted to second Piola–Kirchhoff stress
    /// $\mathbf{S} = J \mathbf{F}^{-1}\boldsymbol{\sigma}\mathbf{F}^{-T}$.
    Lagrangian,
    /// Linear / Eulerian deformation $\mathbf{F} = \mathbf{I} + \boldsymbol{\eta}$ using Cauchy
    /// stress $\boldsymbol{\sigma}$ directly.
    Eulerian,
}

impl StrainConvention {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lagrangian => "lagrangian",
            Self::Eulerian => "eulerian",
        }
    }
}

/// Convert a symmetric $3\times 3$ stress tensor to a Voigt 6-vector `[xx, yy, zz, yz, xz, xy]`.
pub fn stress_to_voigt(sigma: &[[f64; 3]; 3]) -> [f64; 6] {
    [
        sigma[0][0],
        sigma[1][1],
        sigma[2][2],
        0.5 * (sigma[1][2] + sigma[2][1]),
        0.5 * (sigma[0][2] + sigma[2][0]),
        0.5 * (sigma[0][1] + sigma[1][0]),
    ]
}

/// Convert an engineering Voigt strain 6-vector `[e_xx, e_yy, e_zz, 2*e_yz, 2*e_xz, 2*e_xy]`
/// to the symmetric $3\times 3$ strain tensor $\boldsymbol{\eta}$.
pub fn voigt_to_strain_matrix(v: &[f64; 6]) -> Matrix3<f64> {
    Matrix3::new(
        v[0],
        0.5 * v[5],
        0.5 * v[4],
        0.5 * v[5],
        v[1],
        0.5 * v[3],
        0.5 * v[4],
        0.5 * v[3],
        v[2],
    )
}

/// Build the $3\times 3$ deformation gradient $\mathbf{F}$ for Voigt engineering strain `v`
/// under `convention`. Deforms row-stored lattice vectors by `a'[i] = F * a[i]`.
pub fn deformation_gradient(v: &[f64; 6], convention: StrainConvention) -> Result<Matrix3<f64>> {
    let eta = voigt_to_strain_matrix(v);
    match convention {
        StrainConvention::Eulerian => {
            let f = Matrix3::identity() + eta;
            if f.determinant() <= 0.0 {
                return Err(invalid("strain produces non-positive cell volume"));
            }
            Ok(f)
        }
        StrainConvention::Lagrangian => {
            // F = (I + 2 eta)^{1/2} via exact 3x3 symmetric eigendecomposition.
            let c_mat = Matrix3::identity() + 2.0 * eta;
            let eig = SymmetricEigen::new(c_mat);
            let (values, vectors) = mandacaru_math::linalg::verify_symmetric(
                DMatrix::from_column_slice(3, 3, c_mat.as_slice()),
                DVector::from_column_slice(eig.eigenvalues.as_slice()),
                DMatrix::from_column_slice(3, 3, eig.eigenvectors.as_slice()),
            )?;
            let eig = SymmetricEigen {
                eigenvalues: nalgebra::Vector3::from_column_slice(values.as_slice()),
                eigenvectors: Matrix3::from_column_slice(vectors.as_slice()),
            };
            if eig.eigenvalues.iter().any(|&l| l <= 0.0) {
                return Err(invalid(
                    "Lagrangian strain metric I + 2*eta is not positive definite",
                ));
            }
            let sqrt_diag = Matrix3::from_diagonal(&eig.eigenvalues.map(f64::sqrt));
            Ok(eig.eigenvectors * sqrt_diag * eig.eigenvectors.transpose())
        }
    }
}

/// Apply deformation gradient $\mathbf{F}$ to row-stored lattice vectors (`cell[row][cart]`)
/// and Cartesian atomic positions (homogeneous clamped-ion scaling, keeping fractional coords fixed).
pub fn apply_deformation(
    cell: &[[f64; 3]; 3],
    positions: &[[f64; 3]],
    f: &Matrix3<f64>,
) -> ([[f64; 3]; 3], Vec<[f64; 3]>) {
    let new_cell = std::array::from_fn(|row| {
        let v = f * nalgebra::Vector3::from(cell[row]);
        [v[0], v[1], v[2]]
    });
    let new_pos = positions
        .iter()
        .map(|&p| {
            let v = f * nalgebra::Vector3::from(p);
            [v[0], v[1], v[2]]
        })
        .collect();
    (new_cell, new_pos)
}

/// Convert Cauchy stress $\boldsymbol{\sigma}$ at deformation gradient $\mathbf{F}$ to the
/// work-conjugate stress in Voigt notation:
/// - `Lagrangian`: second Piola–Kirchhoff stress $\mathbf{S} = J \mathbf{F}^{-1} \boldsymbol{\sigma} \mathbf{F}^{-T}$
/// - `Eulerian`: Cauchy stress $\boldsymbol{\sigma}$ directly.
pub fn conjugate_voigt_stress(
    cauchy: &[[f64; 3]; 3],
    f: &Matrix3<f64>,
    convention: StrainConvention,
) -> Result<[f64; 6]> {
    match convention {
        StrainConvention::Eulerian => Ok(stress_to_voigt(cauchy)),
        StrainConvention::Lagrangian => {
            let j = f.determinant();
            let f_inv = f
                .try_inverse()
                .ok_or_else(|| invalid("singular deformation gradient"))?;
            let sig = Matrix3::from_fn(|i, k| cauchy[i][k]);
            let pk2 = j * f_inv * sig * f_inv.transpose();
            let arr: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|k| pk2[(i, k)]));
            Ok(stress_to_voigt(&arr))
        }
    }
}

/// $6\times 6$ Bond stress rotation matrix $M_\sigma(R)$ such that
/// $\text{voigt}(R \sigma R^T) = M_\sigma(R)\, \text{voigt}(\sigma)$ and a symmetric stiffness
/// tensor transforms as $C' = M_\sigma(R)\, C\, M_\sigma(R)^T$.
pub fn bond_stress_matrix(r: &Matrix3<f64>) -> Matrix6<f64> {
    let mut m = Matrix6::<f64>::zeros();
    for (p, &(i, j)) in VOIGT_PAIRS.iter().enumerate() {
        for (q, &(k, l)) in VOIGT_PAIRS.iter().enumerate() {
            m[(p, q)] = if k == l {
                r[(i, k)] * r[(j, k)]
            } else {
                r[(i, k)] * r[(j, l)] + r[(i, l)] * r[(j, k)]
            };
        }
    }
    m
}

/// Symmetrize a $6\times 6$ stiffness matrix $C$ by enforcing $C = C^T$ and averaging over all
/// Cartesian point-group rotations $R$: $C_{\text{sym}} = \frac{1}{|G|} \sum_{R\in G} M_\sigma(R) C M_\sigma(R)^T$.
pub fn symmetrize_stiffness(c: &Matrix6<f64>, rotations: &[Matrix3<f64>]) -> Matrix6<f64> {
    let sym = 0.5 * (c + c.transpose());
    if rotations.is_empty() {
        return sym;
    }
    let mut acc = Matrix6::<f64>::zeros();
    for r in rotations {
        let m = bond_stress_matrix(r);
        acc += m * sym * m.transpose();
    }
    acc /= rotations.len() as f64;
    0.5 * (acc + acc.transpose())
}

/// Orthonormal basis $\{B_1, \dots, B_d\}$ of the $G$-invariant subspace of symmetric $6\times 6$
/// elastic stiffness matrices (dimension $d$: 3 cubic, 5 hexagonal, 6–7 tetragonal/trigonal,
/// 9 orthorhombic, 13 monoclinic, 21 triclinic).
pub fn invariant_stiffness_basis(rotations: &[Matrix3<f64>]) -> Vec<Matrix6<f64>> {
    // 21 standard symmetric 6x6 basis matrices.
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(21);
    for i in 0..6 {
        for j in i..6 {
            let mut e = Matrix6::<f64>::zeros();
            e[(i, j)] = 1.0;
            e[(j, i)] = 1.0;
            let proj = symmetrize_stiffness(&e, rotations);
            let mut flat = Vec::with_capacity(36);
            for r in 0..6 {
                for c in 0..6 {
                    flat.push(proj[(r, c)]);
                }
            }
            cols.push(flat);
        }
    }
    // SVD of the 36 x 21 matrix of projected basis vectors extracts an exact orthonormal basis
    // for the invariant subspace regardless of lattice orientation.
    let mat = DMatrix::from_fn(36, 21, |r, c| cols[c][r]);
    let svd = mat.svd(true, false);
    let u = svd.u.expect("SVD U matrix");
    let mut basis = Vec::new();
    for (k, &sv) in svd.singular_values.iter().enumerate() {
        if sv > 1e-8 {
            let mut b = Matrix6::<f64>::zeros();
            for r in 0..6 {
                for c in 0..6 {
                    b[(r, c)] = u[(r * 6 + c, k)];
                }
            }
            // Enforce exact symmetry.
            basis.push(0.5 * (b + b.transpose()));
        }
    }
    basis
}

/// Select the minimal set of unit Voigt strain vectors needed to uniquely determine all
/// symmetry-independent entries of $C_{ij}$ from **stress–strain** relations ($\boldsymbol{\sigma} = C \boldsymbol{\varepsilon}$).
///
/// Works for all 32 point groups in any Cartesian orientation (e.g., returns 2 strains for cubic,
/// 3 for hexagonal, 4 for 4/mmm tetragonal, up to 6 for triclinic).
pub fn minimal_stress_strains(rotations: &[Matrix3<f64>]) -> Vec<[f64; 6]> {
    let basis = invariant_stiffness_basis(rotations);
    let d = basis.len();
    let mut selected: Vec<[f64; 6]> = Vec::new();
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut current_rank = 0usize;

    for v in 0..6 {
        if current_rank >= d {
            break;
        }
        let mut strain = [0.0f64; 6];
        strain[v] = 1.0;
        let eps = Vector6::from_column_slice(&strain);
        let mut trial = rows.clone();
        for comp in 0..6 {
            let row: Vec<f64> = basis.iter().map(|b| (b * eps)[comp]).collect();
            trial.push(row);
        }
        let mat = DMatrix::from_fn(trial.len(), d, |r, c| trial[r][c]);
        let rank = mat
            .svd(false, false)
            .singular_values
            .iter()
            .filter(|&&s| s > 1e-8)
            .count();
        if rank > current_rank {
            selected.push(strain);
            rows = trial;
            current_rank = rank;
        }
    }
    selected
}

/// Select the minimal set of Voigt strain directions needed to uniquely determine all
/// symmetry-independent entries of $C_{ij}$ from **energy–strain** relations
/// ($\Delta E / V_0 = \frac{1}{2} \boldsymbol{\varepsilon}^T C \boldsymbol{\varepsilon}$).
pub fn minimal_energy_strains(rotations: &[Matrix3<f64>]) -> Vec<[f64; 6]> {
    let basis = invariant_stiffness_basis(rotations);
    let d = basis.len();
    // Candidate pool: 6 elementary strains + 15 pairwise combinations (21 total spans all symmetric 6x6).
    let mut candidates: Vec<[f64; 6]> = Vec::with_capacity(21);
    for i in 0..6 {
        let mut s = [0.0; 6];
        s[i] = 1.0;
        candidates.push(s);
    }
    for i in 0..6 {
        for j in (i + 1)..6 {
            let mut s = [0.0; 6];
            s[i] = 1.0;
            s[j] = 1.0;
            candidates.push(s);
        }
    }
    let mut selected = Vec::new();
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut current_rank = 0usize;
    for cand in candidates {
        if current_rank >= d {
            break;
        }
        let eps = Vector6::from_column_slice(&cand);
        let row: Vec<f64> = basis.iter().map(|b| eps.dot(&(b * eps))).collect();
        let mut trial = rows.clone();
        trial.push(row.clone());
        let mat = DMatrix::from_fn(trial.len(), d, |r, c| trial[r][c]);
        let rank = mat
            .svd(false, false)
            .singular_values
            .iter()
            .filter(|&&s| s > 1e-8)
            .count();
        if rank > current_rank {
            selected.push(cand);
            rows = trial;
            current_rank = rank;
        }
    }
    selected
}

/// Fit the symmetry-constrained $6\times 6$ stiffness tensor $C$ from `(strain_voigt, delta_stress_voigt)`
/// linear samples (where `delta_stress = (sigma(+h) - sigma(-h)) / 2` or `sigma(h) - sigma(0)`).
pub fn fit_stiffness_stress_strain(
    samples: &[([f64; 6], [f64; 6])],
    rotations: &[Matrix3<f64>],
) -> Result<(Matrix6<f64>, f64)> {
    let basis = invariant_stiffness_basis(rotations);
    let d = basis.len();
    if samples.is_empty() {
        return Err(invalid("stress-strain fit requires at least one sample"));
    }
    let nrows = samples.len() * 6;
    let mut a_mat = DMatrix::<f64>::zeros(nrows, d);
    let mut b_vec = DVector::<f64>::zeros(nrows);
    for (idx, (strain, stress)) in samples.iter().enumerate() {
        let eps = Vector6::from_column_slice(strain);
        for comp in 0..6 {
            b_vec[idx * 6 + comp] = stress[comp];
            for (k, bk) in basis.iter().enumerate() {
                a_mat[(idx * 6 + comp, k)] = (bk * eps)[comp];
            }
        }
    }
    let svd = a_mat.clone().svd(true, true);
    let coeffs = svd
        .solve(&b_vec, 1e-10)
        .map_err(|e| invalid(format!("elastic stress-strain linear solve failed: {e}")))?;
    let residual = (&a_mat * &coeffs - &b_vec).norm() / (nrows as f64).sqrt();
    let mut c = Matrix6::<f64>::zeros();
    for (k, bk) in basis.iter().enumerate() {
        c += coeffs[k] * bk;
    }
    Ok((symmetrize_stiffness(&c, rotations), residual))
}

/// Fit the symmetry-constrained $6\times 6$ stiffness tensor $C$ from quadratic energy–strain
/// curvatures: each entry `(direction, curvature)` gives
/// `curvature = (E(+h) + E(-h) - 2 E(0)) / (V_0 * h^2) = direction^T C direction`.
pub fn fit_stiffness_energy_strain(
    curvatures: &[([f64; 6], f64)],
    rotations: &[Matrix3<f64>],
) -> Result<(Matrix6<f64>, f64)> {
    let basis = invariant_stiffness_basis(rotations);
    let d = basis.len();
    if curvatures.len() < d {
        return Err(invalid(format!(
            "energy-strain fit needs at least {d} independent strain directions, got {}",
            curvatures.len()
        )));
    }
    let nrows = curvatures.len();
    let mut a_mat = DMatrix::<f64>::zeros(nrows, d);
    let mut b_vec = DVector::<f64>::zeros(nrows);
    for (idx, (dir, curv)) in curvatures.iter().enumerate() {
        let eps = Vector6::from_column_slice(dir);
        b_vec[idx] = *curv;
        for (k, bk) in basis.iter().enumerate() {
            a_mat[(idx, k)] = eps.dot(&(bk * eps));
        }
    }
    let svd = a_mat.clone().svd(true, true);
    let coeffs = svd
        .solve(&b_vec, 1e-10)
        .map_err(|e| invalid(format!("elastic energy-strain linear solve failed: {e}")))?;
    let residual = (&a_mat * &coeffs - &b_vec).norm() / (nrows as f64).sqrt();
    let mut c = Matrix6::<f64>::zeros();
    for (k, bk) in basis.iter().enumerate() {
        c += coeffs[k] * bk;
    }
    Ok((symmetrize_stiffness(&c, rotations), residual))
}

/// [`fit_stiffness_energy_strain`] for chosen strain directions, which need not determine the
/// whole tensor: the entries they do not determine are NaN.
pub fn fit_chosen_energy_strain(
    curvatures: &[([f64; 6], f64)],
    rotations: &[Matrix3<f64>],
) -> Result<(Matrix6<f64>, f64)> {
    let basis = invariant_stiffness_basis(rotations);
    let mut a_mat = DMatrix::<f64>::zeros(curvatures.len(), basis.len());
    let mut b_vec = DVector::<f64>::zeros(curvatures.len());
    for (idx, (direction, curvature)) in curvatures.iter().enumerate() {
        let eps = Vector6::from_column_slice(direction);
        b_vec[idx] = *curvature;
        for (k, bk) in basis.iter().enumerate() {
            a_mat[(idx, k)] = eps.dot(&(bk * eps));
        }
    }
    fit_determined(&a_mat, &b_vec, &basis)
}

/// [`fit_stiffness_stress_strain`] for chosen strain directions: the entries they do not
/// determine are NaN.
pub fn fit_chosen_stress_strain(
    samples: &[([f64; 6], [f64; 6])],
    rotations: &[Matrix3<f64>],
) -> Result<(Matrix6<f64>, f64)> {
    let basis = invariant_stiffness_basis(rotations);
    let mut a_mat = DMatrix::<f64>::zeros(6 * samples.len(), basis.len());
    let mut b_vec = DVector::<f64>::zeros(6 * samples.len());
    for (idx, (strain, stress)) in samples.iter().enumerate() {
        let eps = Vector6::from_column_slice(strain);
        for comp in 0..6 {
            b_vec[idx * 6 + comp] = stress[comp];
            for (k, bk) in basis.iter().enumerate() {
                a_mat[(idx * 6 + comp, k)] = (bk * eps)[comp];
            }
        }
    }
    fit_determined(&a_mat, &b_vec, &basis)
}

/// The least-squares tensor of `a c = b` over the invariant `basis`, keeping the entries that are
/// the same for every solution (their coefficients lie in the row space of `a`).
fn fit_determined(
    a_mat: &DMatrix<f64>,
    b_vec: &DVector<f64>,
    basis: &[Matrix6<f64>],
) -> Result<(Matrix6<f64>, f64)> {
    if b_vec.is_empty() {
        return Err(invalid("the elastic fit requires at least one sample"));
    }
    // Zero rows up to the number of unknowns, so that the thin decomposition holds every row
    // direction of `a`.
    let rows = a_mat.nrows().max(basis.len());
    let square = a_mat.clone().resize(rows, basis.len(), 0.);
    let target = b_vec.clone().resize_vertically(rows, 0.);
    let svd = square.svd(true, true);
    let coeffs = svd
        .solve(&target, 1e-10)
        .map_err(|e| invalid(format!("elastic linear solve failed: {e}")))?;
    let v_t = svd
        .v_t
        .as_ref()
        .ok_or_else(|| invalid("elastic linear solve has no right vectors"))?;
    let residual = (a_mat * &coeffs - b_vec).norm() / (b_vec.len() as f64).sqrt();
    let mut c = Matrix6::<f64>::zeros();
    for (k, bk) in basis.iter().enumerate() {
        c += coeffs[k] * bk;
    }
    let mut c = symmetrize_stiffness(&c, &[Matrix3::identity()]);
    for i in 0..6 {
        for j in 0..6 {
            let free = v_t
                .row_iter()
                .zip(svd.singular_values.iter())
                .any(|(v, &s)| {
                    s <= 1e-10
                        && basis
                            .iter()
                            .enumerate()
                            .map(|(k, bk)| bk[(i, j)] * v[k])
                            .sum::<f64>()
                            .abs()
                            > 1e-8
                });
            if free {
                c[(i, j)] = f64::NAN;
            }
        }
    }
    Ok((c, residual))
}

/// The compliance, moduli and stability of a tensor that is not fully determined: all NaN, no
/// criteria, and not claimed stable.
pub fn undetermined_elastic_analysis() -> (Matrix6<f64>, MechanicalModuli, BornStability) {
    let nan = f64::NAN;
    let moduli = MechanicalModuli {
        bulk_voigt: nan,
        bulk_reuss: nan,
        bulk_hill: nan,
        shear_voigt: nan,
        shear_reuss: nan,
        shear_hill: nan,
        young_voigt: nan,
        young_reuss: nan,
        young_hill: nan,
        poisson_voigt: nan,
        poisson_reuss: nan,
        poisson_hill: nan,
        pugh_ratio: nan,
        universal_anisotropy: nan,
    };
    let stability = BornStability {
        stable: false,
        eigenvalues: [nan; 6],
        criteria: vec![],
    };
    (Matrix6::from_element(nan), moduli, stability)
}

/// Named Born mechanical stability criterion `(expression, value_in_input_units, satisfied)`.
#[derive(Clone, Debug)]
pub struct StabilityCriterion {
    pub name: String,
    pub value: f64,
    pub satisfied: bool,
}

/// Born mechanical stability report.
#[derive(Clone, Debug)]
pub struct BornStability {
    /// True iff all 6 eigenvalues of the symmetric $6\times 6$ stiffness matrix are strictly positive.
    pub stable: bool,
    /// Sorted eigenvalues of $C_{ij}$ (ascending, in the same units as $C_{ij}$).
    pub eigenvalues: [f64; 6],
    /// Crystal-system-specific named algebraic stability checks (Mouhat & Coudert 2014).
    pub criteria: Vec<StabilityCriterion>,
}

/// Derived polycrystalline mechanical moduli (Voigt, Reuss, and Hill averages).
#[derive(Clone, Debug)]
pub struct MechanicalModuli {
    pub bulk_voigt: f64,
    pub bulk_reuss: f64,
    pub bulk_hill: f64,
    pub shear_voigt: f64,
    pub shear_reuss: f64,
    pub shear_hill: f64,
    pub young_voigt: f64,
    pub young_reuss: f64,
    pub young_hill: f64,
    pub poisson_voigt: f64,
    pub poisson_reuss: f64,
    pub poisson_hill: f64,
    /// Pugh ductility ratio $B_H / G_H$ (> 1.75 typically ductile, < 1.75 brittle).
    pub pugh_ratio: f64,
    /// Ranganathan–Ostoja-Starzewski universal elastic anisotropy index
    /// $A^U = 5 (G_V / G_R) + (B_V / B_R) - 6$.
    pub universal_anisotropy: f64,
}

fn young_and_poisson(b: f64, g: f64) -> (f64, f64) {
    let denom = 3.0 * b + g;
    if denom.abs() < 1e-15 {
        (0.0, 0.0)
    } else {
        (9.0 * b * g / denom, (3.0 * b - 2.0 * g) / (2.0 * denom))
    }
}

/// Compute compliance $S = C^{-1}$, Voigt/Reuss/Hill moduli, and Born mechanical stability from
/// a symmetric $6\times 6$ stiffness tensor $C$ (in any consistent pressure unit, e.g. GPa or Ha/Bohr³).
pub fn analyze_elastic_tensor(
    c: &Matrix6<f64>,
    crystal_system: CrystalSystem,
) -> Result<(Matrix6<f64>, MechanicalModuli, BornStability)> {
    let sym = 0.5 * (c + c.transpose());
    let eig = SymmetricEigen::new(sym);
    let (eigenvalues, _) = mandacaru_math::linalg::verify_symmetric(
        DMatrix::from_column_slice(6, 6, sym.as_slice()),
        DVector::from_column_slice(eig.eigenvalues.as_slice()),
        DMatrix::from_column_slice(6, 6, eig.eigenvectors.as_slice()),
    )?;
    let mut vals: [f64; 6] = std::array::from_fn(|i| eigenvalues[i]);
    vals.sort_by(|a, b| a.total_cmp(b));
    let stable = vals[0] > 0.0;

    // Named crystal-system algebraic criteria (standard orientation diagnostics alongside the
    // exact orientation-independent eigenvalue test).
    let mut criteria = Vec::new();
    let push = |list: &mut Vec<StabilityCriterion>, name: &str, value: f64| {
        list.push(StabilityCriterion {
            name: name.to_string(),
            value,
            satisfied: value > 0.0,
        });
    };
    match crystal_system {
        CrystalSystem::Cubic => {
            push(&mut criteria, "C11 - C12 > 0", sym[(0, 0)] - sym[(0, 1)]);
            push(
                &mut criteria,
                "C11 + 2*C12 > 0",
                sym[(0, 0)] + 2.0 * sym[(0, 1)],
            );
            push(&mut criteria, "C44 > 0", sym[(3, 3)]);
        }
        CrystalSystem::Hexagonal => {
            push(
                &mut criteria,
                "C11 - |C12| > 0",
                sym[(0, 0)] - sym[(0, 1)].abs(),
            );
            push(
                &mut criteria,
                "(C11 + C12)*C33 - 2*C13^2 > 0",
                (sym[(0, 0)] + sym[(0, 1)]) * sym[(2, 2)] - 2.0 * sym[(0, 2)].powi(2),
            );
            push(&mut criteria, "C44 > 0", sym[(3, 3)]);
        }
        CrystalSystem::Tetragonal => {
            push(
                &mut criteria,
                "C11 - |C12| > 0",
                sym[(0, 0)] - sym[(0, 1)].abs(),
            );
            push(
                &mut criteria,
                "(C11 + C12)*C33 - 2*C13^2 > 0",
                (sym[(0, 0)] + sym[(0, 1)]) * sym[(2, 2)] - 2.0 * sym[(0, 2)].powi(2),
            );
            push(&mut criteria, "C44 > 0", sym[(3, 3)]);
            push(&mut criteria, "C66 > 0", sym[(5, 5)]);
        }
        CrystalSystem::Trigonal => {
            push(
                &mut criteria,
                "C11 - |C12| > 0",
                sym[(0, 0)] - sym[(0, 1)].abs(),
            );
            push(
                &mut criteria,
                "(C11 + C12)*C33 - 2*C13^2 > 0",
                (sym[(0, 0)] + sym[(0, 1)]) * sym[(2, 2)] - 2.0 * sym[(0, 2)].powi(2),
            );
            push(
                &mut criteria,
                "(C11 - C12)*C44 - 2*C14^2 > 0",
                (sym[(0, 0)] - sym[(0, 1)]) * sym[(3, 3)] - 2.0 * sym[(0, 3)].powi(2),
            );
        }
        CrystalSystem::Orthorhombic => {
            push(&mut criteria, "C11 > 0", sym[(0, 0)]);
            push(
                &mut criteria,
                "C11*C22 - C12^2 > 0",
                sym[(0, 0)] * sym[(1, 1)] - sym[(0, 1)].powi(2),
            );
            let det3 = sym[(0, 0)] * sym[(1, 1)] * sym[(2, 2)]
                + 2.0 * sym[(0, 1)] * sym[(0, 2)] * sym[(1, 2)]
                - sym[(0, 0)] * sym[(1, 2)].powi(2)
                - sym[(1, 1)] * sym[(0, 2)].powi(2)
                - sym[(2, 2)] * sym[(0, 1)].powi(2);
            push(&mut criteria, "det(C_11..33) > 0", det3);
            push(&mut criteria, "C44 > 0", sym[(3, 3)]);
            push(&mut criteria, "C55 > 0", sym[(4, 4)]);
            push(&mut criteria, "C66 > 0", sym[(5, 5)]);
        }
        CrystalSystem::Monoclinic | CrystalSystem::Triclinic => {
            push(&mut criteria, "lambda_min(C) > 0", vals[0]);
        }
    }
    push(&mut criteria, "all_eigenvalues_positive", vals[0]);

    let stability = BornStability {
        stable,
        eigenvalues: vals,
        criteria,
    };

    let s = sym.try_inverse().unwrap_or_else(Matrix6::zeros);

    let c_diag = sym[(0, 0)] + sym[(1, 1)] + sym[(2, 2)];
    let c_off = sym[(0, 1)] + sym[(0, 2)] + sym[(1, 2)];
    let c_shear = sym[(3, 3)] + sym[(4, 4)] + sym[(5, 5)];
    let bulk_voigt = (c_diag + 2.0 * c_off) / 9.0;
    let shear_voigt = (c_diag - c_off + 3.0 * c_shear) / 15.0;

    let s_diag = s[(0, 0)] + s[(1, 1)] + s[(2, 2)];
    let s_off = s[(0, 1)] + s[(0, 2)] + s[(1, 2)];
    let s_shear = s[(3, 3)] + s[(4, 4)] + s[(5, 5)];
    let inv_br = s_diag + 2.0 * s_off;
    let inv_gr = (4.0 * s_diag - 4.0 * s_off + 3.0 * s_shear) / 15.0;
    let bulk_reuss = if inv_br.abs() > 1e-15 {
        1.0 / inv_br
    } else {
        0.0
    };
    let shear_reuss = if inv_gr.abs() > 1e-15 {
        1.0 / inv_gr
    } else {
        0.0
    };

    let bulk_hill = 0.5 * (bulk_voigt + bulk_reuss);
    let shear_hill = 0.5 * (shear_voigt + shear_reuss);

    let (young_voigt, poisson_voigt) = young_and_poisson(bulk_voigt, shear_voigt);
    let (young_reuss, poisson_reuss) = young_and_poisson(bulk_reuss, shear_reuss);
    let (young_hill, poisson_hill) = young_and_poisson(bulk_hill, shear_hill);

    let pugh_ratio = if shear_hill.abs() > 1e-15 {
        bulk_hill / shear_hill
    } else {
        0.0
    };
    let universal_anisotropy = if shear_reuss.abs() > 1e-15 && bulk_reuss.abs() > 1e-15 {
        5.0 * (shear_voigt / shear_reuss) + (bulk_voigt / bulk_reuss) - 6.0
    } else {
        0.0
    };

    let moduli = MechanicalModuli {
        bulk_voigt,
        bulk_reuss,
        bulk_hill,
        shear_voigt,
        shear_reuss,
        shear_hill,
        young_voigt,
        young_reuss,
        young_hill,
        poisson_voigt,
        poisson_reuss,
        poisson_hill,
        pugh_ratio,
        universal_anisotropy,
    };

    Ok((s, moduli, stability))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bond_matrix_preserves_cubic_symmetry_and_minimal_strains() {
        // 48 cubic O_h rotations: all signed 3x3 permutation matrices.
        let mut rots = Vec::new();
        let perms = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for p in perms {
            for s0 in [-1.0, 1.0] {
                for s1 in [-1.0, 1.0] {
                    for s2 in [-1.0, 1.0] {
                        let mut r = Matrix3::zeros();
                        r[(0, p[0])] = s0;
                        r[(1, p[1])] = s1;
                        r[(2, p[2])] = s2;
                        rots.push(r);
                    }
                }
            }
        }
        let basis = invariant_stiffness_basis(&rots);
        assert_eq!(
            basis.len(),
            3,
            "cubic stiffness has 3 independent constants"
        );
        let stress_strains = minimal_stress_strains(&rots);
        assert_eq!(
            stress_strains.len(),
            2,
            "cubic stress-strain needs only 2 minimal strains"
        );
        let energy_strains = minimal_energy_strains(&rots);
        assert_eq!(
            energy_strains.len(),
            3,
            "cubic energy-strain needs 3 minimal strains"
        );

        // Verify analytical Si-like cubic tensor: C11=166, C12=64, C44=80 GPa.
        let mut c = Matrix6::zeros();
        for i in 0..3 {
            c[(i, i)] = 166.0;
            for j in 0..3 {
                if i != j {
                    c[(i, j)] = 64.0;
                }
            }
            c[(3 + i, 3 + i)] = 80.0;
        }
        let sym = symmetrize_stiffness(&c, &rots);
        assert!((sym - c).norm() < 1e-12);
        let (_s, moduli, stab) = analyze_elastic_tensor(&c, CrystalSystem::Cubic).unwrap();
        assert!(stab.stable);
        assert!((moduli.bulk_voigt - (166.0 + 128.0) / 3.0).abs() < 1e-10);
        assert!((moduli.bulk_reuss - moduli.bulk_voigt).abs() < 1e-10);
        assert!(moduli.shear_voigt >= moduli.shear_reuss - 1e-12);
    }

    #[test]
    fn lagrangian_strain_exact_metric() {
        let eps = [0.01, -0.005, 0.002, 0.008, -0.004, 0.006];
        let f = deformation_gradient(&eps, StrainConvention::Lagrangian).unwrap();
        let recovered = 0.5 * (f.transpose() * f - Matrix3::identity());
        let expected = voigt_to_strain_matrix(&eps);
        assert!((recovered - expected).norm() < 1e-14);
    }
}
