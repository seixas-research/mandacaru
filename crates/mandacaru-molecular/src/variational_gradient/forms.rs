//! The two-body density as Coulomb forms in structured pieces.
//!
//! A form `(lambda, U, V)` is `lambda/2 (rho|rho)` with `rho = sum_pq x_pq phi_p phi_q`, `x =
//! sym(U V^T)` (`U`, `V`: `r x c`): the density of a form on the grid is the pointwise sum
//! `sum_c (Phi u_c)(Phi v_c)`, so a form holds `2 r c` numbers where the dense matrix `x` holds
//! `r^2`. The pair matrix of the symmetrized two-body density `Gamma_{(pr),(qs)}` is `sum_k
//! lambda_k vec(x_k) vec(x_k)^T`. Every piece of the relaxed density has its own structure and
//! builds its forms without any `r^2 x r^2` matrix:
//!
//! * the model block (`t = frozen + active` orbitals): the eigenpairs of its pair matrix on the
//!   `t (t + 1)/2` symmetric pair vectors, carried to the frame by the rotation of the model orbitals;
//! * a Fock-type response `sum_pq L_pq [2 (pq|kk) - (pk|kq)]`: one Coulomb cross density (two
//!   forms, `L +- P`) and one exchange form `(l_c, t_k)` per eigenpair of `L` and occupied
//!   orbital `k`;
//! * an occupied-virtual block (MP2 amplitude multipliers): the eigenpairs of an `ov x ov`
//!   matrix, each `x` an occupied-virtual rotation-like matrix of rank at most `min(o, v)`.
use crate::invalid;
use mandacaru_math::Result;
use nalgebra::DMatrix;

/// One Coulomb form of a two-body density: `lambda/2 (rho|rho)`, `rho = sum_c (Phi u_c)(Phi v_c)`,
/// `u_c`, `v_c` the columns of `u`, `v` (`r x c`, coefficients over the frame orbitals).
pub struct Form {
    pub lambda: f64,
    pub u: DMatrix<f64>,
    pub v: DMatrix<f64>,
}

impl Form {
    /// The number of frame orbitals the form is written over.
    pub fn orbitals(&self) -> usize {
        self.u.nrows()
    }

    /// The rank of the outer-product sum.
    pub fn rank(&self) -> usize {
        self.u.ncols()
    }

    /// The symmetric `r x r` matrix `x = sym(U V^T)` (the dense form, for consumers that need
    /// one).
    pub fn dense(&self) -> DMatrix<f64> {
        let x = &self.u * self.v.transpose();
        (&x + x.transpose()) * 0.5
    }

    /// The form of a symmetric matrix `x`: `U = x`, `V = I` (`rho = phi^T x phi`).
    pub fn from_matrix(lambda: f64, x: &DMatrix<f64>) -> Self {
        Self {
            lambda,
            u: (x + x.transpose()) * 0.5,
            v: DMatrix::identity(x.nrows(), x.nrows()),
        }
    }
}

/// The forms of a density as its pieces add them, each with the size `|lambda| ||x||^2` of the
/// pair-matrix eigenvalue it stands for: [`FormSet::finish`] drops those below `1e-12` of the
/// largest, as the eigenproblem of the whole pair matrix did. The two forms of a Coulomb cross
/// density cancel each other's size, so they are [`FormSet::keep`]-ed whatever it is.
#[derive(Default)]
pub struct FormSet {
    forms: Vec<(Form, f64)>,
    kept: Vec<Form>,
}

/// The relative size below which a form is dropped.
const DROP: f64 = 1e-12;

impl FormSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, form: Form, size: f64) {
        self.forms.push((form, size));
    }

    /// Adds a form that is never dropped and does not set the scale of the others.
    pub fn keep(&mut self, form: Form) {
        self.kept.push(form);
    }

    pub fn len(&self) -> usize {
        self.forms.len() + self.kept.len()
    }

    /// The forms added so far with their sizes (no drop applied).
    pub fn entries(&self) -> impl Iterator<Item = &Form> {
        self.forms
            .iter()
            .map(|(form, _)| form)
            .chain(self.kept.iter())
    }

    /// Adds every form of `other`.
    pub fn extend(&mut self, other: FormSet) {
        self.forms.extend(other.forms);
        self.kept.extend(other.kept);
    }

    pub fn is_empty(&self) -> bool {
        self.forms.is_empty() && self.kept.is_empty()
    }

    /// The forms above the drop threshold, in the order they were added.
    pub fn finish(self) -> Result<Vec<Form>> {
        let largest = self.forms.iter().fold(0f64, |a, (_, s)| a.max(*s));
        let mut out = Vec::with_capacity(self.forms.len() + self.kept.len());
        for (form, size) in self.forms {
            if !size.is_finite() || !form.lambda.is_finite() {
                return Err(invalid(
                    "a Coulomb form of the two-body density is not finite",
                ));
            }
            if size > DROP * largest {
                out.push(form);
            }
        }
        for form in self.kept {
            if !form.lambda.is_finite() {
                return Err(invalid(
                    "a Coulomb form of the two-body density is not finite",
                ));
            }
            out.push(form);
        }
        Ok(out)
    }
}

/// The model block: the eigenpairs of the symmetrized pair matrix of a two-body density
/// `Gamma_pqrs` over `t` orbitals (`t^4`, row-major; energy `1/2 sum Gamma_pqrs <pq|rs>`), each
/// eigenvector `x_k` (`t x t`) carried to the frame by `lift` (`r x t`: column `p` is model orbital
/// `p` in the frame) as the form `(lambda_k, lift x_k, lift)`. The eigenproblem is the one of the
/// `t (t + 1)/2` symmetric pair vectors, not of the `t^2` ordered pairs.
pub fn model_forms(set: &mut FormSet, two: &[f64], t: usize, lift: &DMatrix<f64>) -> Result<()> {
    if two.len() != t.pow(4) || two.iter().any(|v| !v.is_finite()) || lift.ncols() != t {
        return Err(invalid(
            "the two-body density must be finite with t^4 entries over t model orbitals",
        ));
    }
    let at = |p: usize, q: usize, r: usize, s: usize| two[((p * t + q) * t + r) * t + s];
    // G[(p r), (q s)] = Gamma_pqrs, symmetrized over p <-> r, q <-> s and the two pairs, acts on
    // the symmetric pair vectors only (the antisymmetric ones are its exact null space and carry
    // no density): its matrix in the orthonormal basis `e_pp`, `(e_pr + e_rp)/sqrt 2` (`p < r`)
    // is `t (t + 1)/2` square, a quarter of the `t^2 x t^2` matrix, and built in one array.
    let pairs: Vec<(usize, usize)> = (0..t).flat_map(|p| (p..t).map(move |r| (p, r))).collect();
    let weight = |(p, r): (usize, usize)| if p == r { 1. } else { std::f64::consts::SQRT_2 };
    let raw = |(p, r): (usize, usize), (q, s): (usize, usize)| {
        0.25 * (at(p, q, r, s) + at(r, q, p, s) + at(p, s, r, q) + at(r, s, p, q))
    };
    let symmetric = DMatrix::from_fn(pairs.len(), pairs.len(), |a, b| {
        let (row, column) = (pairs[a], pairs[b]);
        weight(row) * weight(column) * (0.5 * (raw(row, column) + raw(column, row)))
    });
    // The verified eigensolver: an unverified one can leave the reconstruction off by far more
    // than roundoff, which the force contraction then amplifies.
    let (values, vectors) = mandacaru_math::linalg::real_eigen(symmetric)?;
    let largest = values.iter().fold(0f64, |a, v| a.max(v.abs()));
    for (k, &lambda) in values.iter().enumerate() {
        if lambda.abs() <= 1e-15 * largest {
            continue;
        }
        let v = vectors.column(k);
        let mut x = DMatrix::<f64>::zeros(t, t);
        for (a, &(p, r)) in pairs.iter().enumerate() {
            let value = v[a] / weight((p, r));
            x[(p, r)] = value;
            x[(r, p)] = value;
        }
        set.push(
            Form {
                lambda,
                u: lift * x,
                v: lift.clone(),
            },
            lambda.abs(),
        );
    }
    Ok(())
}

/// The Coulomb forms of a spin-summed two-body density `Gamma_pqrs` over `t` orbitals (energy
/// `1/2 sum Gamma_pqrs <pq|rs>`), written over those orbitals themselves.
pub fn two_body_forms(two: &[f64], t: usize) -> Result<Vec<Form>> {
    let mut set = FormSet::new();
    model_forms(&mut set, two, t, &DMatrix::identity(t, t))?;
    set.finish()
}

/// The two forms `+-kappa/2` of `x = s a +- b / s` of the energy `kappa (a|b)`, `a = rho[A]`, `b =
/// rho[B]` the grid densities of two symmetric matrices: `(a|b) = [(sa + b/s | sa + b/s) - (sa -
/// b/s | sa - b/s)] / 4` for any `s`. The scale `s^2 = |B| / |A|` balances the two parts, so the
/// difference of the two forms never cancels two large numbers when one density dwarfs the other.
pub fn cross_forms(set: &mut FormSet, a: &DMatrix<f64>, b: &DMatrix<f64>, kappa: f64) {
    let (na, nb) = (a.norm(), b.norm());
    if na == 0. || nb == 0. {
        return;
    }
    let s = (nb / na).sqrt();
    for (sign, lambda) in [(1., 0.5 * kappa), (-1., -0.5 * kappa)] {
        let y = a * s + b * (sign / s);
        let x = (&y + y.transpose()) * 0.5;
        set.keep(Form::from_matrix(lambda, &x));
    }
}

/// The exchange forms of the energy `kappa sum_k sum_pq L_pq (p t_k | t_k q)` over the columns
/// `t_k` of `orbitals`: with `L = sum_c mu_c l_c l_c^T` every `(c, k)` is the form
/// `(2 kappa mu_c, l_c, t_k)`.
pub fn exchange_forms(
    set: &mut FormSet,
    l: &DMatrix<f64>,
    orbitals: &DMatrix<f64>,
    kappa: f64,
) -> Result<()> {
    if orbitals.ncols() == 0 {
        return Ok(());
    }
    let (values, vectors) = mandacaru_math::linalg::real_eigen((l + l.transpose()) * 0.5)?;
    let largest = values.iter().fold(0f64, |a, v| a.max(v.abs()));
    for (c, &mu) in values.iter().enumerate() {
        if mu.abs() <= 1e-15 * largest {
            continue;
        }
        let lc = vectors.column(c).into_owned();
        for k in 0..orbitals.ncols() {
            let tk = orbitals.column(k).into_owned();
            let lambda = 2. * kappa * mu;
            // ||sym(l t^T)||^2 = (|l|^2 |t|^2 + (l . t)^2) / 2.
            let size =
                lambda.abs() * 0.5 * (lc.norm_squared() * tk.norm_squared() + lc.dot(&tk).powi(2));
            set.push(
                Form {
                    lambda,
                    u: DMatrix::from_column_slice(lc.len(), 1, lc.as_slice()),
                    v: DMatrix::from_column_slice(tk.len(), 1, tk.as_slice()),
                },
                size,
            );
        }
    }
    Ok(())
}

/// The forms of a pair matrix supported on occupied-virtual orbital pairs. The spaces `(co_s,
/// cv_s)` (`r x o_s`, `r x v_s`: orbitals over the frame) give the pair vectors `w_ia = co_i cv_a^T
/// + cv_a co_i^T`, `matrix` (`N x N`, symmetric, `N = sum o_s v_s`, space-major, `(i, a)` row-major
/// inside a space) the coefficients: the pair matrix is `scale * sum M_{ia,jb} w_ia w_jb^T`, whose
/// eigenpairs `(nu, Y)` are the forms `(scale nu, x = sum Y_ia w_ia)`. Each `x` is carried as
/// `sym(U V^T)` with `U V^T = 2 sum_s co_s Y_s cv_s^T`, written on the thinner side of each block
/// (rank `min(o_s, v_s)` per space).
pub fn pair_forms(
    set: &mut FormSet,
    spaces: &[(&DMatrix<f64>, &DMatrix<f64>)],
    matrix: &DMatrix<f64>,
    scale: f64,
) -> Result<()> {
    let sizes: Vec<usize> = spaces.iter().map(|(o, v)| o.ncols() * v.ncols()).collect();
    let total: usize = sizes.iter().sum();
    if matrix.shape() != (total, total) {
        return Err(invalid(
            "an occupied-virtual pair matrix must match its orbital spaces",
        ));
    }
    if total == 0 {
        return Ok(());
    }
    let (values, vectors) =
        mandacaru_math::linalg::real_eigen((matrix + matrix.transpose()) * 0.5)?;
    let largest = values.iter().fold(0f64, |a, v| a.max(v.abs()));
    for (k, &nu) in values.iter().enumerate() {
        if nu.abs() <= 1e-15 * largest {
            continue;
        }
        let y = vectors.column(k);
        let rows = spaces[0].0.nrows();
        let mut u_columns: Vec<DMatrix<f64>> = Vec::new();
        let mut v_columns: Vec<DMatrix<f64>> = Vec::new();
        let mut offset = 0;
        for (&(co, cv), &size) in spaces.iter().zip(&sizes) {
            let (o, v) = (co.ncols(), cv.ncols());
            if size == 0 {
                continue;
            }
            let block = DMatrix::from_fn(o, v, |i, a| y[offset + i * v + a]);
            offset += size;
            // x = A + A^T with A = co Y cv^T, carried as sym(U V^T) with U V^T = 2 A split on the
            // thinner side (no factorization: nalgebra's SVD of a wide, nearly rank-deficient
            // block is wrong by 1e-5).
            if o <= v {
                u_columns.push(co * 2.);
                v_columns.push(cv * block.transpose());
            } else {
                u_columns.push(co * block * 2.);
                v_columns.push(cv.clone_owned());
            }
        }
        let c: usize = u_columns.iter().map(DMatrix::ncols).sum();
        let mut u = DMatrix::zeros(rows, c);
        let mut v = DMatrix::zeros(rows, c);
        let mut at = 0;
        for (a, b) in u_columns.iter().zip(&v_columns) {
            u.columns_mut(at, a.ncols()).copy_from(a);
            v.columns_mut(at, b.ncols()).copy_from(b);
            at += a.ncols();
        }
        let lambda = scale * nu;
        set.push(Form { lambda, u, v }, lambda.abs() * 2.);
    }
    Ok(())
}
