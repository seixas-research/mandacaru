//! Matrix reverse derivatives for small learned scientific models, in the precision `T` of the
//! calculation (float64 by default). Every retained value and adjoint belongs to the calculation
//! budget.
use crate::{product, running_sum as total, Context, Error, Real, Reservation, Result};
use nalgebra::DMatrix;
pub type Id = usize;
type Matrix<T> = DMatrix<T>;
#[derive(Clone)]
enum Op<T> {
    Leaf,
    Constant,
    Matmul(Id, Id),
    Add(Id, Id),
    Tanh(Id),
    Concat(Vec<Id>),
    Repeat(Id),
    Gather(Id, Vec<usize>),
    Scale(Id, Vec<T>),
    Normalize(Id, T),
}
struct Node<T: Real> {
    value: Matrix<T>,
    gradient: Matrix<T>,
    operation: Op<T>,
    requires_gradient: bool,
    _memory: Reservation,
}
pub struct Tape<T: Real = f64> {
    context: Context,
    nodes: Vec<Node<T>>,
}
fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
fn all_finite<T: Real>(values: &[T], name: &str) -> Result<()> {
    if values.iter().all(|v| v.is_finite_value()) {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{name} must contain only finite values"
        )))
    }
}
impl<T: Real> Tape<T> {
    pub fn new(context: &Context) -> Self {
        Self {
            context: context.clone(),
            nodes: vec![],
        }
    }
    pub fn value(&self, id: Id) -> &Matrix<T> {
        &self.nodes[id].value
    }
    pub fn gradient(&self, id: Id) -> &Matrix<T> {
        &self.nodes[id].gradient
    }
    fn memory(&self, rows: usize, columns: usize, metadata: usize) -> Result<Reservation> {
        self.context.reserve(
            product(&[rows, columns, 2 * std::mem::size_of::<T>()])?
                .checked_add(metadata)
                .and_then(|v| v.checked_add(256))
                .ok_or(Error::Overflow)?,
        )
    }
    fn push(&mut self, value: Matrix<T>, operation: Op<T>, memory: Reservation) -> Id {
        let requires_gradient = match &operation {
            Op::Leaf => true,
            Op::Constant => false,
            Op::Matmul(a, b) | Op::Add(a, b) => {
                self.nodes[*a].requires_gradient || self.nodes[*b].requires_gradient
            }
            Op::Concat(parts) => parts.iter().any(|&id| self.nodes[id].requires_gradient),
            Op::Tanh(a)
            | Op::Repeat(a)
            | Op::Gather(a, _)
            | Op::Scale(a, _)
            | Op::Normalize(a, _) => self.nodes[*a].requires_gradient,
        };
        let gradient = Matrix::zeros(value.nrows(), value.ncols());
        let id = self.nodes.len();
        self.nodes.push(Node {
            value,
            gradient,
            operation,
            requires_gradient,
            _memory: memory,
        });
        id
    }
    pub fn leaf(&mut self, value: &Matrix<T>) -> Result<Id> {
        all_finite(value.as_slice(), "model matrix")?;
        let memory = self.memory(value.nrows(), value.ncols(), 0)?;
        Ok(self.push(value.clone(), Op::Leaf, memory))
    }
    pub fn constant(&mut self, value: &Matrix<T>) -> Result<Id> {
        all_finite(value.as_slice(), "constant model matrix")?;
        let memory = self.memory(value.nrows(), value.ncols(), 0)?;
        Ok(self.push(value.clone(), Op::Constant, memory))
    }
    pub fn matmul(&mut self, a: Id, b: Id) -> Result<Id> {
        if self.value(a).ncols() != self.value(b).nrows() {
            return Err(invalid("matrix derivative product dimensions disagree"));
        }
        let memory = self.memory(self.value(a).nrows(), self.value(b).ncols(), 0)?;
        let value = self.value(a) * self.value(b);
        Ok(self.push(value, Op::Matmul(a, b), memory))
    }
    pub fn add(&mut self, a: Id, b: Id) -> Result<Id> {
        let x = self.value(a);
        let y = self.value(b);
        if x.ncols() != y.ncols() || (x.nrows() != y.nrows() && y.nrows() != 1) {
            return Err(invalid("matrix derivative sum dimensions disagree"));
        }
        let memory = self.memory(x.nrows(), x.ncols(), 0)?;
        let value = Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            x[(r, c)] + y[(if y.nrows() == 1 { 0 } else { r }, c)]
        });
        Ok(self.push(value, Op::Add(a, b), memory))
    }
    pub fn tanh(&mut self, a: Id) -> Result<Id> {
        let memory = self.memory(self.value(a).nrows(), self.value(a).ncols(), 0)?;
        let value = self.value(a).map(|v| v.tanh());
        Ok(self.push(value, Op::Tanh(a), memory))
    }
    pub fn concat(&mut self, parts: &[Id]) -> Result<Id> {
        let rows = parts
            .first()
            .map(|&id| self.value(id).nrows())
            .ok_or_else(|| invalid("concatenation needs a matrix"))?;
        if parts.iter().any(|&id| self.value(id).nrows() != rows) {
            return Err(invalid("concatenated rows must match"));
        }
        let columns = parts.iter().try_fold(0usize, |n, &id| {
            n.checked_add(self.value(id).ncols()).ok_or(Error::Overflow)
        })?;
        let memory = self.memory(rows, columns, product(&[parts.len(), 8])?)?;
        let mut value = Matrix::zeros(rows, columns);
        let mut first = 0;
        for &id in parts {
            let width = self.value(id).ncols();
            value.columns_mut(first, width).copy_from(self.value(id));
            first += width;
        }
        Ok(self.push(value, Op::Concat(parts.to_vec()), memory))
    }
    pub fn repeat(&mut self, a: Id, rows: usize) -> Result<Id> {
        let x = self.value(a);
        if x.nrows() != 1 {
            return Err(invalid("broadcasting requires one row"));
        }
        let memory = self.memory(rows, x.ncols(), 0)?;
        let value = Matrix::from_fn(rows, x.ncols(), |_, c| x[(0, c)]);
        Ok(self.push(value, Op::Repeat(a), memory))
    }
    pub fn gather(&mut self, a: Id, indices: &[usize]) -> Result<Id> {
        let x = self.value(a);
        if indices.iter().any(|&i| i >= x.nrows()) {
            return Err(invalid("gather row exceeds model matrix"));
        }
        let memory = self.memory(indices.len(), x.ncols(), product(&[indices.len(), 8])?)?;
        let value = Matrix::from_fn(indices.len(), x.ncols(), |r, c| x[(indices[r], c)]);
        Ok(self.push(value, Op::Gather(a, indices.to_vec()), memory))
    }
    pub fn scale_rows(&mut self, a: Id, weights: &[T]) -> Result<Id> {
        let x = self.value(a);
        if weights.len() != x.nrows() {
            return Err(invalid("row scales must match the model matrix"));
        }
        all_finite(weights, "row scales")?;
        let memory = self.memory(x.nrows(), x.ncols(), product(&[weights.len(), 8])?)?;
        let value = Matrix::from_fn(x.nrows(), x.ncols(), |r, c| x[(r, c)] * weights[r]);
        Ok(self.push(value, Op::Scale(a, weights.to_vec()), memory))
    }
    pub fn normalize_rows(&mut self, a: Id, epsilon: T) -> Result<Id> {
        let x = self.value(a);
        if x.ncols() == 0 || !epsilon.is_finite_value() || epsilon <= T::ZERO {
            return Err(invalid(
                "normalization requires columns and positive epsilon",
            ));
        }
        let memory = self.memory(x.nrows(), x.ncols(), 0)?;
        let width = T::constant(x.ncols() as f64);
        let mut value = x.clone();
        for r in 0..x.nrows() {
            let mean = total(x.row(r).iter().copied()) / width;
            let sigma = (total(x.row(r).iter().map(|v| (*v - mean).powi(2))) / width).root();
            for c in 0..x.ncols() {
                value[(r, c)] = (x[(r, c)] - mean) / (sigma + epsilon);
            }
        }
        Ok(self.push(value, Op::Normalize(a, epsilon), memory))
    }
    pub fn backward(&mut self, output: Id, seed: &Matrix<T>) -> Result<()> {
        self.backward_many(&[(output, seed.clone())])
    }
    pub fn backward_many(&mut self, outputs: &[(Id, Matrix<T>)]) -> Result<()> {
        if outputs.is_empty() {
            return Err(invalid("reverse derivatives need an output"));
        }
        for (output, seed) in outputs {
            if *output >= self.nodes.len() || seed.shape() != self.value(*output).shape() {
                return Err(invalid("loss adjoint must match the model output"));
            }
            all_finite(seed.as_slice(), "loss adjoint")?;
        }
        let cells = self.nodes.iter().map(|n| n.value.len()).max().unwrap_or(0);
        let _workspace = self.context.reserve(
            product(&[cells, 4 * 2 * std::mem::size_of::<T>()])?
                .checked_add(65536)
                .ok_or(Error::Overflow)?,
        )?;
        for node in &mut self.nodes {
            node.gradient.fill(T::ZERO);
        }
        for (output, seed) in outputs {
            self.nodes[*output].gradient += seed;
        }
        let Some(output) = outputs.iter().map(|(id, _)| *id).max() else {
            return Ok(());
        };
        for id in (0..=output).rev() {
            if !self.nodes[id].requires_gradient {
                continue;
            }
            let operation = self.nodes[id].operation.clone();
            let gradient = self.nodes[id].gradient.clone();
            match operation {
                Op::Leaf | Op::Constant => {}
                Op::Matmul(a, b) => {
                    if self.nodes[a].requires_gradient {
                        let da = &gradient * self.value(b).transpose();
                        self.nodes[a].gradient += da;
                    }
                    if self.nodes[b].requires_gradient {
                        let db = self.value(a).transpose() * &gradient;
                        self.nodes[b].gradient += db;
                    }
                }
                Op::Add(a, b) => {
                    self.nodes[a].gradient += &gradient;
                    if self.value(b).nrows() == gradient.nrows() {
                        self.nodes[b].gradient += &gradient;
                    } else {
                        for c in 0..gradient.ncols() {
                            self.nodes[b].gradient[(0, c)] +=
                                total(gradient.column(c).iter().copied());
                        }
                    }
                }
                Op::Tanh(a) => {
                    for (j, &g) in gradient.iter().enumerate() {
                        let term = g * (T::ONE - self.nodes[id].value[j].powi(2));
                        self.nodes[a].gradient[j] += term;
                    }
                }
                Op::Concat(parts) => {
                    let mut first = 0;
                    for a in parts {
                        let width = self.value(a).ncols();
                        if self.nodes[a].requires_gradient {
                            self.nodes[a].gradient += gradient.columns(first, width);
                        }
                        first += width;
                    }
                }
                Op::Repeat(a) => {
                    for c in 0..gradient.ncols() {
                        self.nodes[a].gradient[(0, c)] += total(gradient.column(c).iter().copied());
                    }
                }
                Op::Gather(a, indices) => {
                    for (r, &target) in indices.iter().enumerate() {
                        for c in 0..gradient.ncols() {
                            self.nodes[a].gradient[(target, c)] += gradient[(r, c)];
                        }
                    }
                }
                Op::Scale(a, weights) => {
                    for r in 0..gradient.nrows() {
                        for c in 0..gradient.ncols() {
                            self.nodes[a].gradient[(r, c)] += gradient[(r, c)] * weights[r];
                        }
                    }
                }
                Op::Normalize(a, epsilon) => {
                    let x = self.value(a);
                    let width = T::constant(x.ncols() as f64);
                    let mut derivative = Matrix::zeros(x.nrows(), x.ncols());
                    for r in 0..x.nrows() {
                        let mean = total(x.row(r).iter().copied()) / width;
                        let sigma =
                            (total(x.row(r).iter().map(|v| (*v - mean).powi(2))) / width).root();
                        let mean_g = total(gradient.row(r).iter().copied()) / width;
                        let cross =
                            total((0..x.ncols()).map(|c| gradient[(r, c)] * (x[(r, c)] - mean)))
                                / width;
                        for c in 0..x.ncols() {
                            derivative[(r, c)] = (gradient[(r, c)] - mean_g) / (sigma + epsilon)
                                - if sigma > T::ZERO {
                                    (x[(r, c)] - mean) * cross / (sigma * (sigma + epsilon).powi(2))
                                } else {
                                    T::ZERO
                                };
                        }
                    }
                    self.nodes[a].gradient += derivative;
                }
            }
        }
        if self
            .nodes
            .iter()
            .flat_map(|n| n.gradient.iter())
            .any(|g| !g.is_finite_value())
        {
            return Err(Error::Kernel("nonfinite model derivative".into()));
        }
        Ok(())
    }
}
