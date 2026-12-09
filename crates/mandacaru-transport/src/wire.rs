//! The numbers a message carries: float32 or float64, each as itself.
//!
//! A float32 calculation sends float32 numbers (four bytes each) and a float64 one float64
//! numbers (eight), so a message is never the widening of what the calculation holds and no
//! reduction adds in a scalar wider than the one the units were formed in. The [`Transport`]
//! trait is object safe, so it cannot take a type parameter: it takes these three enums, one
//! variant per scalar, and the generic front ([`Wire`], [`crate::Ranks`]) picks the variant.
//!
//! [`Wire`] is sealed: the scalars of the engines are `f32` and `f64`, and an MPI datatype is
//! chosen for each.
//!
//! [`Transport`]: crate::Transport

use mandacaru_math::{Error, Result};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// The scalar of a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F64,
}

impl Dtype {
    /// Bytes of one number.
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => std::mem::size_of::<f32>(),
            Self::F64 => std::mem::size_of::<f64>(),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }
}

/// Numbers to send, borrowed.
#[derive(Clone, Copy, Debug)]
pub enum WireRef<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

/// Numbers to receive into, borrowed.
#[derive(Debug)]
pub enum WireMut<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

/// Numbers a message delivered, owned.
#[derive(Clone, Debug, PartialEq)]
pub enum Payload {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl WireRef<'_> {
    pub fn dtype(&self) -> Dtype {
        match self {
            Self::F32(_) => Dtype::F32,
            Self::F64(_) => Dtype::F64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes of the numbers.
    pub fn byte_len(&self) -> usize {
        self.len() * self.dtype().bytes()
    }

    /// A copy of the numbers, which a message holds.
    pub fn to_payload(&self) -> Payload {
        match self {
            Self::F32(v) => Payload::F32(v.to_vec()),
            Self::F64(v) => Payload::F64(v.to_vec()),
        }
    }
}

impl WireMut<'_> {
    pub fn dtype(&self) -> Dtype {
        match self {
            Self::F32(_) => Dtype::F32,
            Self::F64(_) => Dtype::F64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The same numbers, read only.
    pub fn as_wire(&self) -> WireRef<'_> {
        match self {
            Self::F32(v) => WireRef::F32(v),
            Self::F64(v) => WireRef::F64(v),
        }
    }

    /// Overwrites the numbers with `payload`, which must be of the same scalar and length.
    pub fn fill_from(&mut self, payload: &Payload) -> Result<()> {
        match (self, payload) {
            (Self::F32(data), Payload::F32(from)) if data.len() == from.len() => {
                data.copy_from_slice(from);
                Ok(())
            }
            (Self::F64(data), Payload::F64(from)) if data.len() == from.len() => {
                data.copy_from_slice(from);
                Ok(())
            }
            (data, from) => Err(Error::Invalid(format!(
                "a message of {} {} numbers arrived for {} {} numbers",
                from.len(),
                from.dtype().name(),
                data.len(),
                data.dtype().name()
            ))),
        }
    }
}

impl Payload {
    pub fn dtype(&self) -> Dtype {
        match self {
            Self::F32(_) => Dtype::F32,
            Self::F64(_) => Dtype::F64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes of the numbers.
    pub fn byte_len(&self) -> usize {
        self.len() * self.dtype().bytes()
    }

    pub fn as_wire(&self) -> WireRef<'_> {
        match self {
            Self::F32(v) => WireRef::F32(v),
            Self::F64(v) => WireRef::F64(v),
        }
    }
}

/// A scalar a message can carry: `f32` or `f64` (sealed).
pub trait Wire:
    sealed::Sealed + Copy + Default + PartialOrd + std::ops::Add<Output = Self> + Send + Sync + 'static
{
    /// The scalar as a [`Dtype`].
    const DTYPE: Dtype;

    /// The numbers, as a message borrows them.
    fn wire_ref(values: &[Self]) -> WireRef<'_>;
    /// The numbers, as a message fills them.
    fn wire_mut(values: &mut [Self]) -> WireMut<'_>;
    /// The numbers a message delivered, as this scalar: a message of the other scalar raises.
    fn wire_take(payload: Payload) -> Result<Vec<Self>>;
    /// An empty buffer of `len` zeros.
    fn wire_zeros(len: usize) -> Vec<Self> {
        vec![Self::default(); len]
    }
    /// A count or an index, exactly: the scalar holds integers below its mantissa.
    fn wire_exact(value: usize) -> Option<Self>;
    /// A total order that puts a NaN above every number (`total_cmp`).
    fn wire_total(&self, other: &Self) -> std::cmp::Ordering;
    /// The larger of two numbers, the one that is not a NaN if either is (`max`).
    fn wire_max(self, other: Self) -> Self;
    /// The number as a count or an index (`as usize`, after [`Wire::wire_exact`]).
    fn wire_index(self) -> usize;
}

macro_rules! wire {
    ($t:ty, $variant:ident, $dtype:ident, $mantissa:expr) => {
        impl Wire for $t {
            const DTYPE: Dtype = Dtype::$dtype;
            fn wire_ref(values: &[Self]) -> WireRef<'_> {
                WireRef::$variant(values)
            }
            fn wire_mut(values: &mut [Self]) -> WireMut<'_> {
                WireMut::$variant(values)
            }
            fn wire_take(payload: Payload) -> Result<Vec<Self>> {
                match payload {
                    Payload::$variant(values) => Ok(values),
                    other => Err(Error::Invalid(format!(
                        "a message of {} numbers arrived where {} numbers were expected",
                        other.dtype().name(),
                        Dtype::$dtype.name()
                    ))),
                }
            }
            fn wire_exact(value: usize) -> Option<Self> {
                (value as u64 <= 1u64 << $mantissa).then(|| value as $t)
            }
            fn wire_total(&self, other: &Self) -> std::cmp::Ordering {
                self.total_cmp(other)
            }
            fn wire_max(self, other: Self) -> Self {
                self.max(other)
            }
            fn wire_index(self) -> usize {
                self as usize
            }
        }
    };
}

wire!(f32, F32, F32, 24);
wire!(f64, F64, F64, 53);
