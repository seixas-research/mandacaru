//! What a molecule holds at the precision of its calculation: its integrals, its converged state
//! and its model are of one scalar, `f64` or `f32`, and a method of the binding runs once per
//! scalar through the macros below, with the scalar named in the body (`type R = ...`). Nothing is
//! widened: a float32 molecule is consumed by the generic engine as float32 and leaves the
//! binding as numpy arrays of its own type (float32, complex64) and Python floats.
use super::*;

/// The integrals of a molecule at the precision of its calculation.
pub enum Molecule {
    Float64(Arc<MolecularIntegrals<f64>>),
    Float32(Arc<MolecularIntegrals<f32>>),
}

/// A converged state with the integrals it ran on, at the precision of its calculation.
pub enum Held {
    Float64(Arc<MolecularIntegrals<f64>>, Arc<MeanField<f64>>),
    Float32(Arc<MolecularIntegrals<f32>>, Arc<MeanField<f32>>),
}

/// A native model at the precision of the calculation it was built from.
pub enum Source {
    Float64(Arc<Model<f64>>),
    Float32(Arc<Model<f32>>),
}

/// The scalars a molecule is calculated in, and how each holds and hands back its model.
pub trait Native: mandacaru_molecular::real::MolecularReal {
    /// The model of `source` when it was built at this scalar.
    fn model_of(source: &Source) -> Option<&Arc<Model<Self>>>;
    /// `model` as the source of a `PyModel`.
    fn source(model: Arc<Model<Self>>) -> Source;
    /// The state of `held` when it was calculated at this scalar.
    fn state_of(held: &Held) -> Option<&Arc<MeanField<Self>>>;
    /// `integrals` as a molecule.
    fn molecule(integrals: Arc<MolecularIntegrals<Self>>) -> Molecule;
    /// A state with the integrals it ran on.
    fn held(integrals: Arc<MolecularIntegrals<Self>>, state: Arc<MeanField<Self>>) -> Held;
    /// The integrals and the state of `held` at this scalar: shared when they are, rounded once
    /// into it when the calculation ran at the other (a problem of this precision runs in it).
    fn reference_of(held: &Held)
        -> PyResult<(Arc<MolecularIntegrals<Self>>, Arc<MeanField<Self>>)>;
    /// The model of `source` at this scalar, rounded once into it when built at the other.
    fn model_at(source: &Source, context: &Context) -> PyResult<Arc<Model<Self>>>;
    /// The excited state `target` picks of a converged `state`, at this scalar.
    fn excite(
        target: &super::super::excitations::PyExcitedStateTarget,
        integrals: &MolecularIntegrals<Self>,
        state: &MeanField<Self>,
    ) -> mandacaru_math::Result<super::super::excitations::Excited>;
}
impl Native for f64 {
    fn reference_of(held: &Held) -> PyResult<(Arc<MolecularIntegrals<f64>>, Arc<MeanField<f64>>)> {
        match held {
            Held::Float64(i, s) => Ok((i.clone(), s.clone())),
            Held::Float32(i, s) => Ok((
                Arc::new(i.converted::<f64>().map_err(error)?),
                Arc::new(s.converted::<f64>(&i.context).map_err(error)?),
            )),
        }
    }
    fn model_at(source: &Source, context: &Context) -> PyResult<Arc<Model<f64>>> {
        match source {
            Source::Float64(m) => Ok(m.clone()),
            Source::Float32(m) => Ok(Arc::new(m.converted::<f64>(context).map_err(error)?)),
        }
    }
    fn model_of(source: &Source) -> Option<&Arc<Model<f64>>> {
        match source {
            Source::Float64(m) => Some(m),
            Source::Float32(_) => None,
        }
    }
    fn source(model: Arc<Model<f64>>) -> Source {
        Source::Float64(model)
    }
    fn state_of(held: &Held) -> Option<&Arc<MeanField<f64>>> {
        match held {
            Held::Float64(_, s) => Some(s),
            Held::Float32(..) => None,
        }
    }
    fn molecule(integrals: Arc<MolecularIntegrals<f64>>) -> Molecule {
        Molecule::Float64(integrals)
    }
    fn held(integrals: Arc<MolecularIntegrals<f64>>, state: Arc<MeanField<f64>>) -> Held {
        Held::Float64(integrals, state)
    }
    fn excite(
        target: &super::super::excitations::PyExcitedStateTarget,
        integrals: &MolecularIntegrals<f64>,
        state: &MeanField<f64>,
    ) -> mandacaru_math::Result<super::super::excitations::Excited> {
        target.solve(integrals, state)
    }
}
impl Native for f32 {
    fn reference_of(held: &Held) -> PyResult<(Arc<MolecularIntegrals<f32>>, Arc<MeanField<f32>>)> {
        match held {
            Held::Float32(i, s) => Ok((i.clone(), s.clone())),
            Held::Float64(i, s) => Ok((
                Arc::new(i.converted::<f32>().map_err(error)?),
                Arc::new(s.converted::<f32>(&i.context).map_err(error)?),
            )),
        }
    }
    fn model_at(source: &Source, context: &Context) -> PyResult<Arc<Model<f32>>> {
        match source {
            Source::Float32(m) => Ok(m.clone()),
            Source::Float64(m) => Ok(Arc::new(m.converted::<f32>(context).map_err(error)?)),
        }
    }
    fn model_of(source: &Source) -> Option<&Arc<Model<f32>>> {
        match source {
            Source::Float32(m) => Some(m),
            Source::Float64(_) => None,
        }
    }
    fn source(model: Arc<Model<f32>>) -> Source {
        Source::Float32(model)
    }
    fn state_of(held: &Held) -> Option<&Arc<MeanField<f32>>> {
        match held {
            Held::Float32(_, s) => Some(s),
            Held::Float64(..) => None,
        }
    }
    fn molecule(integrals: Arc<MolecularIntegrals<f32>>) -> Molecule {
        Molecule::Float32(integrals)
    }
    fn held(integrals: Arc<MolecularIntegrals<f32>>, state: Arc<MeanField<f32>>) -> Held {
        Held::Float32(integrals, state)
    }
    fn excite(
        target: &super::super::excitations::PyExcitedStateTarget,
        integrals: &MolecularIntegrals<f32>,
        state: &MeanField<f32>,
    ) -> mandacaru_math::Result<super::super::excitations::Excited> {
        target.solve_narrow(integrals, state)
    }
}
/// The model of `model` at the scalar `R` (`None` when no model is given); a model of the other
/// precision is refused.
pub(crate) fn typed_model<R: Native>(model: Option<&PyModel>) -> PyResult<Option<&Model<R>>> {
    model
        .map(|m| {
            R::model_of(&m.source)
                .map(|arc| &**arc)
                .ok_or_else(precisions_differ)
        })
        .transpose()
}

impl Held {
    /// The context the integrals live in.
    pub fn context(&self) -> &Context {
        match self {
            Held::Float64(i, _) => &i.context,
            Held::Float32(i, _) => &i.context,
        }
    }
}
impl Molecule {
    /// The number of spatial orbitals.
    pub fn m(&self) -> usize {
        match self {
            Molecule::Float64(i) => i.m(),
            Molecule::Float32(i) => i.m(),
        }
    }
    pub fn context(&self) -> &Context {
        match self {
            Molecule::Float64(i) => &i.context,
            Molecule::Float32(i) => &i.context,
        }
    }
}

/// The error of a model and a state that were built at different precisions.
pub(crate) fn precisions_differ() -> PyErr {
    PyValueError::new_err(
        "the model, the problem and the reference of a calculation must have the same precision",
    )
}

/// Run `$body` once per precision of the integrals, with the scalar named `$r` and the integrals
/// bound to `$i`.
macro_rules! with_molecule {
    ($molecule:expr, ($r:ident, $i:ident) => $body:expr) => {
        match $molecule {
            $crate::molecular::Molecule::Float64($i) => {
                #[allow(dead_code)]
                type $r = f64;
                $body
            }
            $crate::molecular::Molecule::Float32($i) => {
                #[allow(dead_code)]
                type $r = f32;
                $body
            }
        }
    };
}
/// Run `$body` once per precision of the state, with the scalar named `$r`, the integrals bound
/// to `$i` and the state to `$s`.
macro_rules! with_held {
    ($held:expr, ($r:ident, $i:ident, $s:ident) => $body:expr) => {
        match $held {
            #[allow(unused_variables)]
            $crate::molecular::Held::Float64($i, $s) => {
                #[allow(dead_code)]
                type $r = f64;
                $body
            }
            #[allow(unused_variables)]
            $crate::molecular::Held::Float32($i, $s) => {
                #[allow(dead_code)]
                type $r = f32;
                $body
            }
        }
    };
}
/// Run `$body` once per precision of the model, with the scalar named `$r` and the model bound
/// to `$m`.
macro_rules! with_source {
    ($source:expr, ($r:ident, $m:ident) => $body:expr) => {
        match $source {
            $crate::molecular::Source::Float64($m) => {
                #[allow(dead_code)]
                type $r = f64;
                $body
            }
            $crate::molecular::Source::Float32($m) => {
                #[allow(dead_code)]
                type $r = f32;
                $body
            }
        }
    };
}
/// [`with_held`] with a model of the same precision bound to `$m`; a model of the other
/// precision is refused.
macro_rules! with_held_model {
    ($held:expr, $source:expr, ($r:ident, $i:ident, $s:ident, $m:ident) => $body:expr) => {
        match ($held, $source) {
            ($crate::molecular::Held::Float64($i, $s), $crate::molecular::Source::Float64($m)) => {
                #[allow(dead_code)]
                type $r = f64;
                $body
            }
            ($crate::molecular::Held::Float32($i, $s), $crate::molecular::Source::Float32($m)) => {
                #[allow(dead_code)]
                type $r = f32;
                $body
            }
            _ => Err($crate::molecular::held::precisions_differ()),
        }
    };
}
/// [`with_held_model`] with the quantum problem of the calculation, bound to `$p`. The problem's
/// precision is the scalar of the run: a molecule or a model calculated at the other precision is
/// rounded once into it first (`Native::reference_of`, `Native::model_at`), and the answer is the
/// problem's.
macro_rules! with_held_problem {
    ($held:expr, $source:expr, $problem:expr, ($r:ident, $i:ident, $s:ident, $m:ident, $p:ident) => $body:expr) => {
        match $problem {
            $crate::quantum::Problem::Float64($p) => {
                #[allow(dead_code)]
                type $r = f64;
                let (reference_i, reference_s) =
                    <f64 as $crate::molecular::held::Native>::reference_of($held)?;
                let reference_m =
                    <f64 as $crate::molecular::held::Native>::model_at($source, $held.context())?;
                let ($i, $s, $m) = (&reference_i, &reference_s, &reference_m);
                $body
            }
            $crate::quantum::Problem::Float32($p) => {
                #[allow(dead_code)]
                type $r = f32;
                let (reference_i, reference_s) =
                    <f32 as $crate::molecular::held::Native>::reference_of($held)?;
                let reference_m =
                    <f32 as $crate::molecular::held::Native>::model_at($source, $held.context())?;
                let ($i, $s, $m) = (&reference_i, &reference_s, &reference_m);
                $body
            }
        }
    };
}
pub(crate) use {with_held, with_held_model, with_held_problem, with_molecule, with_source};
