//! The clamp of a frame density at zero, shared by every noncollinear point function.
//!
//! The frame densities of a spinor state are `(n -+ |m|) / 2` (and `(tau_0 -+ |T|) / 2` for the
//! kinetic density). For an exact density matrix they are nonnegative, but a computed one is a
//! difference of two numbers of size `n`: where the exact value is zero (a fully polarized state,
//! the node of a minority orbital, the stationary point of a one-orbital channel) its sign is the
//! sign of a rounding. The collinear unrestricted code takes the spin densities as given, never
//! clamps, and applies the slope of the functional at zero. The noncollinear clamp does the same
//! within round-off and cuts a clearly negative value off, so the one decision lives here and each
//! arithmetic (plain `f64`, dual numbers, series, the twenty-slope jet of the meta-GGA) only
//! applies it to its value and slopes.

use mandacaru_math::Real;

/// The relative size (of `n`) of a frame density `(n -+ |m|) / 2` around zero that is round-off,
/// not a density.
///
/// A value within `DENSITY_NOISE * |n|` of zero, on either side, is the rounding of a difference of
/// two numbers of size `n` (a few ulp, about `1e-16` relative: a fully polarized state along an
/// axis gave `|m|` within 1 to 3 ulp of `n`). The clamp sets such a value to zero and keeps its
/// slopes and the indicator one, instead of letting them flip with the sign of `1e-17`: without the
/// band the potentials of the two frame densities stepped by 0.11 Ha (LDA) and 0.20 Ha (PBE) with
/// that sign. The band is two-sided because the collinear unrestricted code, which takes a state
/// with no minority density as exactly zero there, applies the slopes of the functional at that
/// zero, and a gradient functional's slope in the minority density is not continuous at zero: plain
/// PBE's spin scaling `phi(z)` has `phi' ~ (1 - z)^(-1/3)` at its floor `1 - z = 1e-12`, so the
/// minority potential at `n = 0.1` is 25.4 Ha at `n_dn = 0`, 23.9 at `1e-13 n`, 17.6 at `1e-12 n`
/// and 4.2 at `1e-10 n`, and a positive rounding of `1e-16 n` moves it by 1e-3 Ha. Only a value set
/// to exactly zero reproduces the collinear number. `1e-10` is about `2e5` times the largest
/// measured rounding of `n - |m|` (`5.4e-16` relative, along an axis).
///
/// The trade-off is deliberate. The noncollinear point function equals the unrestricted one
/// wherever the minority ratio `n_min / n` is above the band, and, inside it, equals the
/// unrestricted one at an exactly zero minority density (the collinear limit). A genuine minority
/// density below `1e-10 n` is therefore treated as zero, where the collinear code applies its real
/// value.
///
/// What is known of the cost. With the harness and the diffuse analytic bases, O2, CN, N and BeH
/// reach no ratio below `1e-6` on the grid (0.5 Bohr spacing). In a complete basis the ratio
/// reaches `1e-10` only far out: about 55 Bohr for O2, where `n` is about `1e-38`, and about 59
/// Bohr for CN, where `n` is about `1e-35`. The one case with grid points in the band is a model
/// basis (analytic, vanishing linearly at its cutoff) whose minority orbital ends before the
/// majority ones, the N quartet: up to 12 of 15625 points at the finite-range edge, moving a
/// minority virtual level by 2.8e-8 Ha (PBE) and 2.1e-6 Ha (r2SCAN). That is an existence proof on
/// an unconverged grid and cell, not a bound; energies and occupied levels moved by less than
/// `1e-12` Ha at every band.
///
/// A narrower band restores the collinear twin at ratios down to `5e-14` but breaks the tilted fully
/// polarized spinor-versus-unrestricted levels, so the width stays here. That the remnant of a
/// tilted state is larger than the rounding along an axis is the measured outcome; that the cause
/// is the rounding of the rotated density matrix, and not an SCF remnant, is a hypothesis, not
/// measured.
///
/// The band-edge test (`the_minority_band_edge` in `noncollinear_gga_point.rs`) covers the LDA and
/// GGA layer only. The meta-GGA point function (`noncollinear_meta`) and the frame indicators of
/// the exchange-correlation shares (`noncollinear_xc`) apply the same band and have no band-edge
/// test of their own.
pub(crate) const DENSITY_NOISE: f64 = 1e-10;

/// The relative size (of `tau_0`) of a kinetic frame density `(tau_0 -+ |T|) / 2` below zero that
/// is round-off, not a negative density. The frame kinetic densities are the eigenvalues of the
/// positive semidefinite `2 x 2` kinetic matrix of the spinor state, so they are nonnegative for an
/// exact density matrix, and a value within this band of zero is the rounding of a difference of
/// two numbers of size `tau_0` (a minority one-orbital channel at a stationary point of its
/// orbital, such as the bond midpoint of a symmetric molecule, where the exact value is zero). The
/// clamp ([`Clamp::of`]) sets such a value to zero and keeps its slopes: the indicator of the
/// unclamped branch stays one, as the collinear sum of squares keeps it, instead of flipping with
/// the sign of `1e-17`. The band is one-sided, unlike [`DENSITY_NOISE`]: the meta-GGA is smooth
/// through `tau = 0`, so a tiny positive kinetic density is left as it is.
pub(crate) const KINETIC_NOISE: f64 = 1e-10;

/// How a value is clamped at zero within a band of round-off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Clamp {
    /// Clear of the band and not negative: the value and its slopes stay, indicator one. For a
    /// kinetic density ([`Clamp::of`]) that is every value at or above zero; for a frame density
    /// ([`Clamp::of_density`]) it is a value above the band, so an exact zero is `Rounded`.
    Open,
    /// Within the band of zero (below it for a kinetic density, on either side for a frame
    /// density): round-off of a nonnegative quantity. The value is zero, the slopes stay,
    /// indicator one.
    Rounded,
    /// Below zero by more than the band: the value and every slope are zero, indicator zero.
    Cut,
}

impl Clamp {
    /// The branch of `value` clamped at zero, with `noise >= 0` the band below zero that is
    /// round-off.
    pub(crate) fn of<T: Real>(value: T, noise: T) -> Self {
        if value >= T::ZERO {
            Self::Open
        } else if value >= -noise {
            Self::Rounded
        } else {
            Self::Cut
        }
    }

    /// The branch of a frame DENSITY `value` clamped at zero, with `noise >= 0` the band around
    /// zero that is round-off: a value within it on either side is `Rounded` (value exactly zero,
    /// slopes and indicator kept, what the collinear code has at a zero spin density), above it
    /// `Open`, below it `Cut`. A kinetic density keeps [`Self::of`], which leaves a tiny positive
    /// value as it is: the kinetic functional is smooth through `tau = 0`, while the density
    /// slope is not.
    pub(crate) fn of_density<T: Real>(value: T, noise: T) -> Self {
        if value.mag() <= noise {
            Self::Rounded
        } else if value > T::ZERO {
            Self::Open
        } else {
            Self::Cut
        }
    }

    /// The factor of the chain rule through the clamp: zero on the cut branch, one elsewhere.
    pub(crate) fn indicator(self) -> f64 {
        f64::from(self != Self::Cut)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The band is `pub(crate)`, so the integration test of the band edge names its own copy,
    /// `BAND` in `crates/mandacaru-core/tests/math_models/noncollinear_gga_point.rs`. A change of
    /// `DENSITY_NOISE` moves that constant with it, and this test.
    #[test]
    fn the_density_band_is_the_one_the_band_edge_test_names() {
        assert_eq!(DENSITY_NOISE, 1e-10);
    }

    #[test]
    fn a_density_within_the_band_on_either_side_of_zero_is_round_off() {
        let noise = 1e-10 * 0.3;
        assert_eq!(Clamp::of_density(0.1, noise), Clamp::Open);
        assert_eq!(Clamp::of_density(2. * noise, noise), Clamp::Open);
        assert_eq!(Clamp::of_density(noise, noise), Clamp::Rounded);
        assert_eq!(Clamp::of_density(1e-17, noise), Clamp::Rounded);
        assert_eq!(Clamp::of_density(0., noise), Clamp::Rounded);
        assert_eq!(Clamp::of_density(-1e-17, noise), Clamp::Rounded);
        assert_eq!(Clamp::of_density(-noise, noise), Clamp::Rounded);
        assert_eq!(Clamp::of_density(-2. * noise, noise), Clamp::Cut);
        // a zero band is the plain clamp for a positive value and for a negative one
        assert_eq!(Clamp::of_density(1e-17, 0.), Clamp::Open);
        assert_eq!(Clamp::of_density(-1e-17, 0.), Clamp::Cut);
        // the kinetic clamp keeps a tiny positive value as it is
        assert_eq!(Clamp::of(1e-17, noise), Clamp::Open);
    }

    #[test]
    fn an_exact_zero_density_is_rounded_with_no_nan_in_its_indicator() {
        let clamp = Clamp::of_density(0., 0.);
        assert_eq!(clamp, Clamp::Rounded);
        assert_eq!(clamp.indicator(), 1.);
        // the value the arithmetics keep is zero and the indicator is a finite one, never NaN
        assert!(clamp.indicator().is_finite());
        assert_eq!(Clamp::of_density(-0., 0.), Clamp::Rounded);
    }

    #[test]
    fn a_value_within_the_band_below_zero_is_round_off_and_a_clear_one_is_cut() {
        let noise = 1e-10 * 0.3;
        assert_eq!(Clamp::of(0.1, noise), Clamp::Open);
        assert_eq!(Clamp::of(0., noise), Clamp::Open);
        assert_eq!(Clamp::of(-1e-17, noise), Clamp::Rounded);
        assert_eq!(Clamp::of(-noise, noise), Clamp::Rounded);
        assert_eq!(Clamp::of(-2. * noise, noise), Clamp::Cut);
        assert_eq!(Clamp::of(-1e-17, 0.), Clamp::Cut);
        assert_eq!(
            [Clamp::Open, Clamp::Rounded, Clamp::Cut].map(Clamp::indicator),
            [1., 1., 0.]
        );
    }
}
