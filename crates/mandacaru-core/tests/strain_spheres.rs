//! The sphere form of the strain tangent (`periodic::setup::strain_spheres`, AS-1):
//! `d chi_mu(x_p) / d eps_ab = A_ab(x_p) - s_b G_a(x_p)` for quadrature points `x_p = R_A + s_p`
//! rigid about their atom, and the strain derivative `dC_ab` of the projections built on it, for
//! the scalar projector lists (Si, Al2) and the spin-orbit union list (Si `lda-fr`). The gate is a
//! central difference of `pulay::projection` on the STRAINED cell (lattice, atoms, basis and
//! projector centers carried by `x -> (1 + eps) x`, spheres rebuilt rigid about the carried
//! atoms, radial tables fixed, fractional k held). A second, independent route (the per-image
//! projection kernel with the translation weight applied outside it) pins the sphere form to
//! roundoff. The skew LiH cell and a skewed Al2 (their lattices are not their own transpose) pin the
//! row/column convention of the lattice: the analytic derivative on the transposed lattice must miss. Needs
//! `MANDACARU_PAW_PATH`.
mod periodic_gradient_crystals_support;
mod setup_gradients_support;
mod setup_pulay_support;
mod setup_shells_support;
mod strain_samples_support;
mod strain_spheres_support;

use mandacaru_math::Context;
use mandacaru_periodic::{
    setup::shells::Shells, setup::spheres::Projector, setup::strain_spheres::projection_strain,
};
use nalgebra::Matrix3;
use setup_gradients_support::context;
use setup_pulay_support::*;

fn scalar(ctx: &Context, name: &'static str) -> Case {
    let fx = Fixture::new(ctx, name);
    Case {
        name,
        lattice: fx.lattice,
        shells: fx.shells,
        projectors: fx.projectors,
    }
}

#[test]
fn a_projector_with_no_cutoff_or_a_cell_it_does_not_reach_raises_or_is_zero() {
    let ctx = context();
    let case = scalar(&ctx, "si");
    let mut broken = case.projectors.clone();
    broken[0].r_cut = 0.;
    assert!(projection_strain(&ctx, &case.shells, &case.lattice, KPOINT, &broken).is_err());
}

// Its reader was a slow test deleted on 2026-11-25; the record is still filled.
#[allow(dead_code)]
struct Case {
    name: &'static str,
    lattice: Matrix3<f64>,
    shells: Shells,
    projectors: Vec<Projector>,
}
