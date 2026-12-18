//! Optical response of a crystal in its static LCAO basis: the momentum matrix of the Bloch states
//! and the diamagnetic band sum, and the real-time propagation in the velocity gauge that reads it.
//! The frequency-domain dielectric function ([`dielectric`]) reads the momentum too, and the
//! Bethe-Salpeter excitons ([`bse`]) read its columns. The frequency-domain sums visit one k-point
//! per star of the operations the setup kept and complete the sum by the group average ([`zone`]);
//! their band windows must hold whole degenerate multiplets (`band_window`).
/// Runs `$body` with `$read` the [`Sampler`](crate::bloch_mesh::Sampler) of the crystal in the
/// scalar of its precision, from the sampler `$sampler` of the float64 view a caller holds: a
/// float32 crystal and its result are narrowed once (exactly: they hold float32 values) and read
/// in float32, any other is read as given. `$body` is compiled for both scalars, so it names no
/// precision; it may use `?` (the macro is used inside a function returning
/// `mandacaru_math::Result`) and returns the same type from both.
macro_rules! in_scalar {
    ($sampler:expr, |$read:ident| $body:expr) => {{
        let given: &$crate::bloch_mesh::Sampler<'_> = $sampler;
        if $crate::bloch_mesh::reads_in_float32(given.crystal) {
            let narrow = given.crystal.converted::<f32>()?;
            let narrow_state = given.state.converted::<f32>(&given.crystal.context)?;
            let $read = &$crate::bloch_mesh::Sampler::new(&narrow, &narrow_state, given.setup)?;
            $body
        } else {
            let $read = given;
            $body
        }
    }};
}
pub(crate) use in_scalar;

mod band_window;
pub mod bse;
pub mod dielectric;
pub mod eels;
pub mod momentum;
pub mod nlo;
pub mod realtime;
pub mod xas;
pub mod zone;
