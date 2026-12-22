//! Optical response of a crystal in its static LCAO basis: the momentum matrix of the Bloch states
//! and the diamagnetic band sum, and the real-time propagation in the velocity gauge that reads it.
//! The frequency-domain dielectric function ([`dielectric`]) reads the momentum too, and the
//! Bethe-Salpeter excitons ([`bse`]) read its columns. The frequency-domain sums visit one k-point
//! per star of the operations the setup kept and complete the sum by the group average ([`zone`]);
//! their band windows must hold whole degenerate multiplets (`band_window`).

mod band_window;
pub mod bse;
pub mod dielectric;
pub mod eels;
pub mod momentum;
pub mod nlo;
pub mod realtime;
pub mod xas;
pub mod zone;
