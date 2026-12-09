//! TEMPORARY bridge (with `integrals/widen.rs`): a float32 state as the float64-typed
//! [`MeanField`] the consumers still take. It exists only so that the SCF of a float32
//! calculation runs in float32 while the consumers move to the generic scalar one at a time,
//! and is deleted with the last of them. The widening itself is the seam's
//! ([`MeanField::widened_state`]).
use super::*;

impl MeanField<f32> {
    /// This state with every number widened exactly (TEMPORARY).
    pub fn widened(&self, context: &mandacaru_math::Context) -> Result<MeanField<f64>> {
        self.widened_state(context)
    }
}
