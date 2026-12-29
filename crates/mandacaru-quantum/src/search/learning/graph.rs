//! Hamiltonian factor-graph and excitation descriptors for learned proposals.
use crate::QuantumProblem;
use mandacaru_algebra::{CrystalMomentum, CrystalPointSymmetry, Encoding, Scalar};
use mandacaru_math::{gemm::raised_tolerance, product, Context, Error, Real, Reservation, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use serde_json::Value;
pub type Matrix<R = f64> = DMatrix<R>;
/// The graph of one problem, in the precision `R` of the calculation that reads it.
pub struct BipartiteGraph<R: Real = f64> {
    /// Qubit node features (`n x 8`: `[ref, coord, z_diag, deg_log, qx, qy, qz, is_bloch]`).
    pub qubit: Matrix<R>,
    pub term: Matrix<R>,
    pub incidence: [Matrix<R>; 3],
    pub weighted: [Matrix<R>; 3],
    pub pool: [Matrix<R>; 3],
    pub descriptors: Matrix<R>,
    /// Order-aware non-commuting qubit-support overlap between pool generators (`p x p`, `BG3`).
    pub overlap: Matrix<R>,
    pub term_weights: Vec<R>,
    pub support: Vec<R>,
    pub reach: Vec<R>,
    pub global: Matrix<R>,
    pub reference_energy: R,
    _memory: Reservation,
}
fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
fn terms<R: Real>(value: &Value, n: usize) -> Result<Vec<(String, Complex<R>)>> {
    value
        .as_array()
        .ok_or_else(|| invalid("model terms must be an array"))?
        .iter()
        .map(|value| {
            let row = value
                .as_array()
                .filter(|v| v.len() == 3)
                .ok_or_else(|| invalid("model terms need label, real and imaginary coefficient"))?;
            let label = row[0]
                .as_str()
                .filter(|v| v.len() == n && v.bytes().all(|b| b"IXYZ".contains(&b)))
                .ok_or_else(|| invalid("model Pauli labels disagree with the register"))?;
            let real = row[1]
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| invalid("model coefficients must be finite"))?;
            let imag = row[2]
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| invalid("model coefficients must be finite"))?;
            // A JSON number is float64: the stored problem is the outside interface.
            Ok((
                label.to_owned(),
                Complex::new(R::constant(real), R::constant(imag)),
            ))
        })
        .collect()
}
impl<R: Real> BipartiteGraph<R> {
    pub fn from_metadata(context: &Context, value: &Value) -> Result<Self> {
        if value["format"] != "mandacaru-search-problem" || value["version"] != 1 {
            return Err(invalid("unsupported learned-proposal problem format"));
        }
        let n = value["num_qubits"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| invalid("model problem needs a qubit count"))?;
        let m = value["spatial_orbitals"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| invalid("model problem needs an orbital count"))?;
        let particles = value["num_particles"]
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| invalid("model problem needs two spin counts"))?;
        let a = particles[0]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| invalid("invalid model alpha count"))?;
        let b = particles[1]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| invalid("invalid model beta count"))?;
        let encoding = Encoding::new(
            value["mapping"]
                .as_str()
                .ok_or_else(|| invalid("model problem needs an encoding"))?,
            m.checked_mul(2).ok_or(Error::Overflow)?,
            [a, b],
        )?;
        if encoding.n_qubits() != n {
            return Err(invalid(
                "model problem encoding disagrees with its register",
            ));
        }
        let h = terms(&value["hamiltonian"], n)?;
        let pool = value["pool"]
            .as_array()
            .ok_or_else(|| invalid("model problem needs an excitation pool"))?
            .iter()
            .map(|v| terms(v, n))
            .collect::<Result<Vec<_>>>()?;
        let mut graph = Self::new(context, n, encoding.reference(), &h, &pool)?;
        if let Some(mom) = value.get("momentum").filter(|v| !v.is_null()) {
            let mesh_arr = mom["mesh"]
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or_else(|| invalid("model momentum needs a 3-element mesh"))?;
            let mesh = [
                usize::try_from(mesh_arr[0].as_u64().unwrap_or(0))
                    .map_err(|_| invalid("invalid mesh"))?,
                usize::try_from(mesh_arr[1].as_u64().unwrap_or(0))
                    .map_err(|_| invalid("invalid mesh"))?,
                usize::try_from(mesh_arr[2].as_u64().unwrap_or(0))
                    .map_err(|_| invalid("invalid mesh"))?,
            ];
            let orb_k = mom["orbital_k"]
                .as_array()
                .ok_or_else(|| invalid("model momentum needs orbital_k entries"))?
                .iter()
                .map(|row| {
                    let r = row
                        .as_array()
                        .filter(|a| a.len() == 3)
                        .ok_or_else(|| invalid("orbital_k entries need 3 integers"))?;
                    Ok([
                        r[0].as_i64().ok_or_else(|| invalid("invalid orbital_k"))?,
                        r[1].as_i64().ok_or_else(|| invalid("invalid orbital_k"))?,
                        r[2].as_i64().ok_or_else(|| invalid("invalid orbital_k"))?,
                    ])
                })
                .collect::<Result<Vec<_>>>()?;
            let momentum = CrystalMomentum::new(mesh, orb_k)?;
            graph = graph.with_momentum(&momentum);
        }
        Ok(graph)
    }
    /// The graph of a problem, built from its operators in the problem's precision.
    pub fn from_problem(problem: &QuantumProblem<R>) -> Result<Self>
    where
        R: Scalar,
    {
        let _temporary = problem.context.reserve(product(&[
            problem.hamiltonian.terms.len()
                + problem
                    .pool
                    .iter()
                    .map(|g| g.operator.terms.len())
                    .sum::<usize>(),
            problem.hamiltonian.n + 64,
        ])?)?;
        let pool = problem
            .pool
            .iter()
            .map(|g| g.operator.labels())
            .collect::<Vec<_>>();
        let mut graph = Self::new(
            &problem.context,
            problem.hamiltonian.n,
            problem.encoding.reference(),
            &problem.hamiltonian.labels(),
            &pool,
        )?;
        if let Some(momentum) = &problem.momentum {
            graph = graph.with_momentum(momentum);
        } else if let Some(point_symmetry) = &problem.point_symmetry {
            // Annotate qubit vertices with up to three real point-group characters (crystal or
            // molecular) when crystal momentum is absent.
            graph = graph.with_point_symmetry(point_symmetry);
        }
        Ok(graph)
    }
    /// Annotates qubit vertices with up to three real point-symmetry characters in columns
    /// `4..8` (`[chi_0, chi_1, chi_2, 1.0]`) when crystal momentum is absent.
    pub fn with_point_symmetry(mut self, symmetry: &CrystalPointSymmetry) -> Self {
        let n = self.qubit.nrows();
        let m = symmetry.n_orbitals();
        if m == 0 || symmetry.characters.is_empty() {
            return self;
        }
        for i in 0..n {
            for axis in 0..symmetry.characters.len().min(3) {
                self.qubit[(i, 4 + axis)] = R::constant(symmetry.characters[axis][i % m].re);
            }
            self.qubit[(i, 7)] = R::ONE;
        }
        self
    }
    /// Annotates qubit vertices with crystal momentum directly in columns `4..8` (`[qx, qy, qz, 1.0]`).
    pub fn with_momentum(mut self, momentum: &CrystalMomentum) -> Self {
        let n = self.qubit.nrows();
        let m = momentum.orbital_k.len();
        if m == 0 {
            return self;
        }
        let wrap = |q: i64, size: usize| -> f64 {
            let s = size.max(1) as f64;
            let f = (q.rem_euclid(size as i64)) as f64 / s;
            if f > 0.5 {
                f - 1.
            } else {
                f
            }
        };
        for i in 0..n {
            let k = momentum.orbital_k[i % m];
            for axis in 0..3 {
                self.qubit[(i, 4 + axis)] = R::constant(wrap(k[axis], momentum.mesh[axis]));
            }
            self.qubit[(i, 7)] = R::ONE;
        }
        self
    }
    pub fn new(
        context: &Context,
        n: usize,
        reference: u64,
        h: &[(String, Complex<R>)],
        pool: &[Vec<(String, Complex<R>)>],
    ) -> Result<Self> {
        let hermitian = raised_tolerance::<R>(1e-12, 64);
        if n == 0
            || n > 62
            || reference >= (1u64 << n)
            || h.iter().any(|(_, c)| c.im.abs() > hermitian)
        {
            return Err(invalid(
                "factor graphs need a positive register and a Hermitian Hamiltonian",
            ));
        }
        let t = h.len();
        let p = pool.len();
        let sizes = [
            product(&[t, n, 6])?,
            product(&[p, n, 3])?,
            product(&[p, p])?,
            product(&[t, 8])?,
            product(&[n, 8])?,
            product(&[p, 4])?,
            3,
        ];
        let cells = sizes
            .into_iter()
            .try_fold(0usize, |a, b| a.checked_add(b).ok_or(Error::Overflow))?;
        let memory = context.reserve(
            product(&[cells, std::mem::size_of::<R>()])?
                .checked_add(product(&[n + t + p, 128])?)
                .ok_or(Error::Overflow)?,
        )?;
        let mut incidence = std::array::from_fn(|_| Matrix::<R>::zeros(t, n));
        let mut weighted = std::array::from_fn(|_| Matrix::<R>::zeros(t, n));
        let mut pool_edges = std::array::from_fn(|_| Matrix::<R>::zeros(p, n));
        let mut descriptors = Matrix::<R>::zeros(p, 4);
        let mut term = Matrix::<R>::zeros(t, 6);
        let mut qubit = Matrix::<R>::zeros(n, 8);
        let count = |k: usize| R::constant(k as f64);
        let norm = |c: &Complex<R>| c.re.hypot(c.im);
        let scale = h
            .iter()
            .map(|(_, c)| norm(c))
            .fold(R::ZERO, |a, v| a.max(v));
        let scale = if scale > R::ZERO { scale } else { R::ONE };
        let mut reference_energy = R::ZERO;
        let mut weights = vec![R::ZERO; t];
        let mut support = vec![R::ZERO; t];
        let mut reach = vec![R::ZERO; n];
        let mut degree = vec![R::ZERO; n];
        let letter = |b: u8| match b {
            b'X' => Some(0),
            b'Y' => Some(1),
            b'Z' => Some(2),
            _ => None,
        };
        for (a, (label, coefficient)) in h.iter().enumerate() {
            if label.len() != n
                || label.bytes().any(|b| !b"IXYZ".contains(&b))
                || !coefficient.re.is_finite_value()
                || !coefficient.im.is_finite_value()
            {
                return Err(invalid("invalid factor graph Hamiltonian term"));
            }
            let magnitude = norm(coefficient) / scale;
            weights[a] = magnitude;
            let counts: Vec<_> = (0..3)
                .map(|s| label.bytes().filter(|&b| letter(b) == Some(s)).count())
                .collect();
            let size = counts.iter().sum::<usize>();
            if counts[0] + counts[1] == 0 {
                let odd = label
                    .bytes()
                    .enumerate()
                    .filter(|(i, b)| *b == b'Z' && reference & (1 << (n - 1 - i)) != 0)
                    .count()
                    % 2
                    != 0;
                reference_energy += coefficient.re * if odd { -R::ONE } else { R::ONE };
            }
            term[(a, 0)] = magnitude;
            term[(a, 1)] = (magnitude + R::constant(1e-6)).ln();
            term[(a, 2)] = count(size) / count(n);
            for s in 0..3 {
                term[(a, 3 + s)] = count(counts[s]) / count(n);
            }
            for (i, b) in label.bytes().enumerate() {
                if let Some(s) = letter(b) {
                    incidence[s][(a, i)] = R::ONE;
                    weighted[s][(a, i)] = magnitude;
                    degree[i] += R::ONE;
                    reach[i] += magnitude;
                    if size == 1 && s == 2 {
                        qubit[(i, 2)] += coefficient.re / scale;
                    }
                }
            }
            support[a] = R::ONE / R::constant(size as f64 + 1e-12);
        }
        for (i, row) in reach.iter_mut().enumerate() {
            *row = R::ONE / (*row + R::constant(1e-12));
            qubit[(i, 0)] = if reference & (1 << (n - 1 - i)) != 0 {
                R::ONE
            } else {
                R::ZERO
            };
            qubit[(i, 1)] = count(i) / count(n.saturating_sub(1).max(1));
            qubit[(i, 3)] = degree[i].ln_1p() / count(t.max(1)).ln_1p();
        }
        for (mu, terms) in pool.iter().enumerate() {
            let total = terms.iter().fold(R::ZERO, |sum, (_, c)| sum + norm(c));
            if total == R::ZERO {
                continue;
            }
            for (label, coefficient) in terms {
                if label.len() != n
                    || label.bytes().any(|b| !b"IXYZ".contains(&b))
                    || !coefficient.re.is_finite_value()
                    || !coefficient.im.is_finite_value()
                {
                    return Err(invalid("invalid factor graph excitation term"));
                }
                let counts: Vec<_> = (0..3)
                    .map(|s| label.bytes().filter(|&b| letter(b) == Some(s)).count())
                    .collect();
                let size = counts.iter().sum::<usize>();
                let denominator = count(size.max(1));
                let weight = norm(coefficient) / total;
                descriptors[(mu, 0)] += weight * count(size) / count(n);
                for s in 0..3 {
                    descriptors[(mu, s + 1)] += weight * count(counts[s]) / denominator;
                }
                for (i, b) in label.bytes().enumerate() {
                    if let Some(s) = letter(b) {
                        pool_edges[s][(mu, i)] += weight / denominator;
                    }
                }
            }
        }
        let mut overlap = Matrix::<R>::zeros(p, p);
        for mu in 0..p {
            for nu in mu..p {
                let mut sum = R::ZERO;
                for i in 0..n {
                    let (x0, y0, z0) = (
                        pool_edges[0][(mu, i)],
                        pool_edges[1][(mu, i)],
                        pool_edges[2][(mu, i)],
                    );
                    let (x1, y1, z1) = (
                        pool_edges[0][(nu, i)],
                        pool_edges[1][(nu, i)],
                        pool_edges[2][(nu, i)],
                    );
                    sum += x0 * (y1 + z1) + y0 * (x1 + z1) + z0 * (x1 + y1);
                }
                let clipped = sum.min(R::ONE);
                overlap[(mu, nu)] = clipped;
                overlap[(nu, mu)] = clipped;
            }
        }
        Ok(Self {
            qubit,
            term,
            incidence,
            weighted,
            pool: pool_edges,
            descriptors,
            overlap,
            term_weights: weights,
            support,
            reach,
            global: Matrix::<R>::from_row_slice(
                1,
                3,
                &[scale.ln(), count(n).ln(), count(t).ln_1p()],
            ),
            reference_energy,
            _memory: memory,
        })
    }
}
pub fn compress<T: Real>(value: T) -> T {
    value.sgn() * (value.mag() / T::constant(1e-5)).ln_1p()
}
/// The features of the insertion candidates at one state, in the precision `T` of the calculation
/// that produced the gradients.
pub struct Candidates<T: Real = f64> {
    pub occupancy: DMatrix<T>,
    pub positional: DMatrix<T>,
    pub operators: Vec<usize>,
    pub descriptors: DMatrix<T>,
    /// Depth-weighted non-commuting overlap of each candidate with the active circuit `sequence` (`BG3`).
    pub sequence_overlap: Vec<T>,
    _memory: Reservation,
}
impl<T: Real> Candidates<T> {
    pub fn new(
        context: &Context,
        graph: &BipartiteGraph<T>,
        sequence: &[usize],
        operators: &[usize],
        gradients: &[T],
        energy_above_reference: T,
    ) -> Result<Self> {
        let pool = graph.descriptors.nrows();
        let rows = operators.len();
        if gradients.len() != pool
            || sequence.iter().chain(operators).any(|&i| i >= pool)
            || gradients.iter().any(|g| !g.is_finite_value())
            || !energy_above_reference.is_finite_value()
        {
            return Err(invalid(
                "candidate descriptors must match the excitation pool",
            ));
        }
        let memory = context.reserve(
            pool.checked_mul(16)
                .and_then(|v| v.checked_add(rows.checked_mul(104)?))
                .ok_or(Error::Overflow)?,
        )?;
        let mut occupancy = DMatrix::<T>::zeros(1, pool);
        let mut positional = DMatrix::<T>::zeros(1, pool);
        let mut descriptors = DMatrix::<T>::zeros(rows, 9);
        let mut sequence_overlap = vec![T::ZERO; rows];
        let maximum =
            gradients
                .iter()
                .map(|g| g.mag())
                .fold(T::ZERO, |most, g| if g > most { g } else { most });
        let length = sequence.len();
        let sum_positions =
            T::constant(length as f64) * T::constant((length + 1) as f64) / T::constant(2.);
        let one = T::ONE;
        for (position, &op) in sequence.iter().enumerate() {
            occupancy[(0, op)] += one / T::constant(length.max(1) as f64);
            positional[(0, op)] += T::constant((position + 1) as f64)
                / if sum_positions > one {
                    sum_positions
                } else {
                    one
                };
        }
        for r in 0..rows {
            let mu = operators[r];
            for column in 0..4 {
                descriptors[(r, column)] = graph.descriptors[(mu, column)];
            }
            descriptors[(r, 4)] = if maximum > T::ZERO {
                gradients[mu].mag() / maximum
            } else {
                T::ZERO
            };
            descriptors[(r, 5)] = compress(gradients[mu].mag());
            descriptors[(r, 6)] = compress(energy_above_reference);
            descriptors[(r, 7)] = T::constant(sequence.iter().filter(|&&i| i == mu).count() as f64);
            descriptors[(r, 8)] = T::constant(length as f64);
            if length > 0 {
                let mut acc = T::ZERO;
                for (position, &op) in sequence.iter().enumerate() {
                    acc += (T::constant((position + 1) as f64) / sum_positions)
                        * graph.overlap[(mu, op)];
                }
                sequence_overlap[r] = acc;
            }
        }
        Ok(Self {
            occupancy,
            positional,
            operators: operators.to_vec(),
            descriptors,
            sequence_overlap,
            _memory: memory,
        })
    }

    /// Unified 12-feature candidate rows: `[descriptors(9), sequence_overlap, compressed_curvature, norm_pos]`.
    pub fn edit_features(
        &self,
        curvatures: Option<&[T]>,
        positions: Option<&[usize]>,
    ) -> Vec<[T; 12]> {
        let n_rows = self.operators.len();
        let length = {
            let first = self.descriptors.get((0, 8)).copied().unwrap_or(T::ZERO);
            if first > T::ONE {
                first
            } else {
                T::ONE
            }
        };
        (0..n_rows)
            .map(|r| {
                let mut row = [T::ZERO; 12];
                for c in 0..9 {
                    row[c] = self.descriptors[(r, c)];
                }
                row[9] = self.sequence_overlap[r];
                row[10] = curvatures
                    .and_then(|c| c.get(self.operators[r]).copied())
                    .map(compress)
                    .unwrap_or(T::ZERO);
                let pos = T::constant(
                    positions
                        .and_then(|p| p.get(r).copied())
                        .unwrap_or(self.descriptors[(r, 8)].report() as usize)
                        as f64,
                );
                row[11] = pos / length;
                row
            })
            .collect()
    }
}
