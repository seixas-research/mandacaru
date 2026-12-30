//! The exact-exchange gradient terms of several states of one k-point from one set of pair
//! solves. Every orbital of the states lies in the span of `r` real functions `w_x` (orthonormal
//! coefficient columns), so each pair density is a linear combination of the `r (r + 1) / 2`
//! densities `w_x w_y`: their potentials and atom fields are mapped once and combined for each
//! state (both are linear in the density), and the quadratic strain derivative of all states is
//! summed as one symmetric matrix over those densities and diagonalized.
use super::{
    ewald::Electrostatics,
    solid::{Solid, State},
};
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::Complex;

/// The largest store of the shared potentials and fields (bytes); beyond it each state is solved
/// on its own.
const STORE: usize = 1 << 30;

pub(super) struct Span<R: MolecularReal> {
    pairs: Vec<(usize, usize)>,
    density: Vec<Vec<R>>,
    potential: Vec<Vec<R>>,
    /// `[density][atom][point]`.
    field: Vec<Vec<Vec<[R; 3]>>>,
    /// Per state and block, the used orbitals in the span (`r x used`).
    orbitals: Vec<Vec<DMatrix<Complex<R>>>>,
    /// `sum gamma (a a^T + b b^T)` of the pair densities `sum (a_p + i b_p) density_p`.
    quadratic: DMatrix<f64>,
}

/// The span's view of one state.
pub(super) struct Shared<'a, R: MolecularReal> {
    pub span: &'a mut Span<R>,
    pub state: usize,
}

/// `sum_p z_p x_p` of the real vectors `x`, as two real vectors.
fn combine<R: MolecularReal>(z: &[Complex<R>], x: &[Vec<R>]) -> (Vec<R>, Vec<R>) {
    let n = x[0].len();
    let (mut re, mut im) = (vec![R::ZERO; n], vec![R::ZERO; n]);
    for (z, x) in z.iter().zip(x) {
        for g in 0..n {
            re[g] += z.re * x[g];
            im[g] += z.im * x[g];
        }
    }
    (re, im)
}

impl<R: MolecularReal> Shared<'_, R> {
    /// The pair `conj(psi_j) psi_i` of used bands `j`, `i` of `block` in the span's densities.
    pub fn pair(&self, block: usize, j: usize, i: usize) -> Vec<Complex<R>> {
        let u = &self.span.orbitals[self.state][block];
        self.span
            .pairs
            .iter()
            .map(|&(x, y)| {
                let mut z = u[(x, j)].conj() * u[(y, i)];
                if x != y {
                    z += u[(y, j)].conj() * u[(x, i)];
                }
                z
            })
            .collect()
    }

    pub fn potential(&self, z: &[Complex<R>]) -> (Vec<R>, Vec<R>) {
        combine(z, &self.span.potential)
    }

    /// The atom fields of the real and the imaginary part of the pair density.
    pub fn fields(&self, z: &[Complex<R>]) -> (Vec<Vec<[R; 3]>>, Vec<Vec<[R; 3]>>) {
        let span = &*self.span;
        let atoms = span.field[0].len();
        let n = span.field[0][0].len();
        let mut re = vec![vec![[R::ZERO; 3]; n]; atoms];
        let mut im = re.clone();
        for (z, f) in z.iter().zip(&span.field) {
            for a in 0..atoms {
                for g in 0..n {
                    for k in 0..3 {
                        re[a][g][k] += z.re * f[a][g][k];
                        im[a][g][k] += z.im * f[a][g][k];
                    }
                }
            }
        }
        (re, im)
    }

    /// Adds `gamma (v(Re rho) + v(Im rho))` to the quadratic form of the strain derivative.
    pub fn strain(&mut self, gamma: R, z: &[Complex<R>], imaginary: bool) {
        let n = z.len();
        for p in 0..n {
            for q in 0..n {
                let mut v = z[p].re * z[q].re;
                if imaginary {
                    v += z[p].im * z[q].im;
                }
                self.span.quadratic[(p, q)] += (gamma * v).report();
            }
        }
    }
}

impl<R: MolecularReal> Span<R> {
    /// The strain derivative of the quadratic form: one evaluation per eigenvector.
    pub fn virial(&self, solid: &Solid<R>, es: &Electrostatics<R>) -> [[R; 3]; 3] {
        let n = self.pairs.len();
        let eigen = SymmetricEigen::new(self.quadratic.clone());
        let largest = eigen.eigenvalues.iter().fold(0f64, |a, v| a.max(v.abs()));
        let none = vec![0.; solid.grid.rules.len()];
        let mut out = [[R::ZERO; 3]; 3];
        for k in 0..n {
            let value = eigen.eigenvalues[k];
            if value.abs() <= 1e-15 * largest {
                continue;
            }
            let mut rho = vec![R::ZERO; solid.grid.len()];
            for p in 0..n {
                let c = R::constant(eigen.eigenvectors[(p, k)]);
                for (o, d) in rho.iter_mut().zip(&self.density[p]) {
                    *o += c * *d;
                }
            }
            let v = es.virial_at(&solid.grid, &rho, &none, None);
            for i in 0..3 {
                for j in 0..3 {
                    out[i][j] += R::constant(value) * v[i][j];
                }
            }
        }
        out
    }
}

impl<R: MolecularReal> Solid<R> {
    /// The span of the used orbitals of `states` (all of one exchange kernel), with its potentials
    /// and fields; `None` when it would not save solves, exceed [`STORE`], or the functions are
    /// not real.
    pub(super) fn exchange_span(&self, states: &[&State<R>]) -> Result<Option<Span<R>>> {
        let basis = states[0].coefficients[0].nrows();
        let mut columns: Vec<f64> = vec![];
        let mut ordered = 0;
        let used: Vec<Vec<Vec<usize>>> = states
            .iter()
            .map(|s| s.occupations.iter().map(|f| self.used_bands(f)).collect())
            .collect();
        for (state, used) in states.iter().zip(&used) {
            for (c, used) in state.coefficients.iter().zip(used) {
                ordered += used.len() * used.len();
                for &i in used {
                    columns.extend((0..basis).map(|a| c[(a, i)].re.report()));
                    columns.extend((0..basis).map(|a| c[(a, i)].im.report()));
                }
            }
        }
        if columns.is_empty() {
            return Ok(None);
        }
        let all = DMatrix::from_column_slice(basis, columns.len() / basis, &columns);
        let svd = all.svd(true, false);
        let u = svd.u.expect("left vectors were asked for");
        let largest = svd.singular_values.iter().fold(0f64, |a, &v| a.max(v));
        let kept: Vec<usize> = (0..svd.singular_values.len())
            .filter(|&i| svd.singular_values[i] > 1e-12 * largest)
            .collect();
        let r = kept.len();
        let w = DMatrix::from_fn(basis, r, |a, i| {
            Complex::new(R::constant(u[(a, kept[i])]), R::ZERO)
        });
        let pairs: Vec<(usize, usize)> = (0..r).flat_map(|x| (x..r).map(move |y| (x, y))).collect();
        let n = self.grid.len();
        let atoms = self.grid.rules.len();
        let store = pairs.len() * n * (2 + 3 * atoms) * std::mem::size_of::<R>();
        if pairs.len() >= ordered || store > STORE {
            return Ok(None);
        }
        let (values, imaginary) = self.bloch_k(0).value.bands(&w);
        if imaginary.iter().any(|v| v.mag() > R::constant(1e-12)) {
            return Ok(None);
        }
        let density: Vec<Vec<R>> = pairs
            .iter()
            .map(|&(x, y)| (0..n).map(|g| values[(g, x)] * values[(g, y)]).collect())
            .collect();
        let es = self.exchange_es(states[0].exchange_omega);
        let zeros: Vec<(Vec<R>, Vec<R>)> = density
            .iter()
            .map(|d| (d.clone(), vec![R::ZERO; n]))
            .collect();
        let potential = Self::pair_potentials_at(es, &self.grid, None, &zeros)?
            .into_iter()
            .map(|(v, _)| v)
            .collect();
        let rows: Vec<&[R]> = density.iter().map(|d| d.as_slice()).collect();
        let field = es.hartree_fields_many_at(&self.grid, &rows, None);
        let orbitals = states
            .iter()
            .zip(&used)
            .map(|(state, used)| {
                state
                    .coefficients
                    .iter()
                    .zip(used)
                    .map(|(c, used)| {
                        let cu = DMatrix::from_fn(basis, used.len(), |a, i| c[(a, used[i])]);
                        w.transpose() * cu
                    })
                    .collect()
            })
            .collect();
        let count = pairs.len();
        Ok(Some(Span {
            pairs,
            density,
            potential,
            field,
            orbitals,
            quadratic: DMatrix::zeros(count, count),
        }))
    }
}
