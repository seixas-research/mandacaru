//! What a periodic calculation holds at the precision of its crystal: the crystal and its
//! converged state are of one scalar, `f64` or `f32`, and a method of the binding runs once per
//! scalar through the macros below, with the scalar named in the body (`type R = ...`). Nothing
//! is widened: a float32 crystal is consumed by the generic engine as float32, and what leaves
//! the binding is reported as the `f64` of the Python interface, value by value.
use mandacaru_math::Context;
use mandacaru_periodic::{Crystal, PeriodicResult};
use std::sync::Arc;

/// A crystal at the precision of its setup.
#[derive(Clone)]
pub enum Built {
    Float64(Arc<Crystal<f64>>),
    Float32(Arc<Crystal<f32>>),
}

/// A converged state with the crystal it was solved on, at their precision.
#[derive(Clone)]
pub enum Solved {
    Float64(Arc<Crystal<f64>>, Arc<PeriodicResult<f64>>),
    Float32(Arc<Crystal<f32>>, Arc<PeriodicResult<f32>>),
}

/// Runs `$body` once per precision of the crystal, with the scalar named `$r` and the crystal
/// (`&Arc<Crystal<R>>`) bound to `$c`.
macro_rules! with_built {
    ($built:expr, ($r:ident, $c:ident) => $body:expr) => {
        match $built {
            $crate::periodic_held::Built::Float64($c) => {
                #[allow(dead_code)]
                type $r = f64;
                $body
            }
            $crate::periodic_held::Built::Float32($c) => {
                #[allow(dead_code)]
                type $r = f32;
                $body
            }
        }
    };
}
/// Runs `$body` once per precision of the state, with the scalar named `$r`, the crystal bound
/// to `$c` and the state to `$s`.
macro_rules! with_solved {
    ($solved:expr, ($r:ident, $c:ident, $s:ident) => $body:expr) => {
        match $solved {
            $crate::periodic_held::Solved::Float64($c, $s) => {
                #[allow(dead_code)]
                type $r = f64;
                let _ = (&$c, &$s);
                $body
            }
            $crate::periodic_held::Solved::Float32($c, $s) => {
                #[allow(dead_code)]
                type $r = f32;
                let _ = (&$c, &$s);
                $body
            }
        }
    };
}
pub(crate) use {with_built, with_solved};

impl Built {
    /// A crystal read from a file or from arrays, which the loader holds as float64 whatever
    /// its precision tag says: a float32 crystal is rounded to float32 once (its values are
    /// float32 numbers already, so nothing changes).
    pub fn from_loaded(crystal: Crystal<f64>) -> mandacaru_math::Result<Self> {
        if crystal.precision == mandacaru_math::storage::Precision::Float32 {
            Ok(Built::Float32(Arc::new(crystal.converted::<f32>()?)))
        } else {
            Ok(Built::Float64(Arc::new(crystal)))
        }
    }
    /// How many symmetry operations exchange the spin channels.
    pub fn flipped_operations(&self) -> usize {
        with_built!(self, (R, c) => c.flipped_operations())
    }
    /// Whether the crystal keeps any symmetry operation.
    pub fn has_operations(&self) -> bool {
        with_built!(self, (R, c) => !c.permutations.is_empty())
    }
    pub fn context(&self) -> &Context {
        with_built!(self, (R, c) => &c.context)
    }
}
impl Solved {
    pub fn context(&self) -> &Context {
        with_solved!(self, (R, c, s) => &c.context)
    }
    /// The crystal of this state.
    pub fn built(&self) -> Built {
        match self {
            Solved::Float64(c, _) => Built::Float64(c.clone()),
            Solved::Float32(c, _) => Built::Float32(c.clone()),
        }
    }
}

/// The values of `values` as the `f64` of the Python interface, each widened exactly.
pub fn reported<R: mandacaru_math::Real>(values: &[R]) -> Vec<f64> {
    values.iter().map(|v| v.report()).collect()
}

/// The scalars a periodic calculation runs in, and how each holds its crystal and state.
pub trait Precise: mandacaru_periodic::real::PeriodicReal {
    /// `crystal` and its `state` as a [`Solved`].
    fn solved(crystal: Arc<Crystal<Self>>, state: Arc<PeriodicResult<Self>>) -> Solved;
}
impl Precise for f64 {
    fn solved(crystal: Arc<Crystal<f64>>, state: Arc<PeriodicResult<f64>>) -> Solved {
        Solved::Float64(crystal, state)
    }
}
impl Precise for f32 {
    fn solved(crystal: Arc<Crystal<f32>>, state: Arc<PeriodicResult<f32>>) -> Solved {
        Solved::Float32(crystal, state)
    }
}
