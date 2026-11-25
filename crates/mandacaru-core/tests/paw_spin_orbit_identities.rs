//! What the spin-orbit block must satisfy: the Dirac atom's levels average to its scalar levels,
//! each `j` is recovered exactly from the stored average and `L.S` pair, the reference levels of
//! the two branches split as the Dirac atom's do, and the `(2j+1)`-weighted average of the
//! branches reduces to the scalar channel. The datasets are generated with the production
//! recipe of each element.
mod paw_spin_orbit_support;

use mandacaru_core::models::configuration::valence_subshells;
use mandacaru_core::models::relativity::{degeneracy, SPEED_OF_LIGHT};
use mandacaru_core::paw::generate::spin_orbit::{branches, kappas, lowest_level, recover, weights};
use mandacaru_core::paw::record::Array;
use nalgebra::DMatrix;
use paw_spin_orbit_support::items::Owned;
use paw_spin_orbit_support::{context, loaded, open, Case, LIGHT};

/// Tolerance of the first-order estimate, from the measured sodium, iron 3p and iron 3d values.
const FIRST_ORDER: f64 = 0.05;
/// Tolerance of the j average against the scalar channel, as a fraction of the j splitting.
const REDUCTION: f64 = 0.02;

fn matrix(a: &Array) -> DMatrix<f64> {
    DMatrix::from_row_slice(a.shape()[0], a.shape()[1], a.data())
}

fn scale(m: &DMatrix<f64>) -> f64 {
    m.iter().fold(0., |s, x| f64::max(s, x.abs())).max(1e-300)
}

/// `V_j = V_avg + V_SO (L.S)_j`: each branch comes back from the stored pair on its own block,
/// and the blocks do not couple.
#[test]
fn each_j_is_recovered_exactly_from_the_stored_average_and_coupling() {
    let shared = loaded("lda-fr_Na");
    let (ctx, case, generated) = (&shared.ctx, &shared.case, &shared.generated);
    let owned = Owned::of(case, generated);
    let inputs = owned.inputs(case, generated);
    let mut worst: f64 = 0.;
    for (&l, so) in &generated.dataset.spin_orbit {
        let l = l as usize;
        let [down, up] = branches(ctx, &inputs, l).unwrap();
        let count = down.projectors.len();
        for (stored_average, stored_coupling, got) in [
            (&so.average, &so.coupling, (&down.ionic, &up.ionic)),
            (
                &so.average_screened,
                &so.coupling_screened,
                (&down.screened, &up.screened),
            ),
            (
                &so.overlap_average,
                &so.overlap_coupling,
                (&down.overlap, &up.overlap),
            ),
        ] {
            let (average, coupling) = (matrix(stored_average), matrix(stored_coupling));
            for (up_branch, expected) in [(false, got.0), (true, got.1)] {
                let back = recover(l, &average, &coupling, up_branch, count);
                worst = worst.max((back - expected).amax() / scale(expected));
            }
            // The off-diagonal blocks are exactly zero.
            for i in 0..count {
                for j in 0..count {
                    assert_eq!(average[(i, count + j)], 0.);
                    assert_eq!(coupling[(count + j, i)], 0.);
                }
            }
        }
    }
    println!("Na: branches recovered from (average, coupling) to {worst:.2e}");
    assert!(worst < 1e-14, "{worst:e}");
}

/// Whether the atom re-solved the `(n, l, kappa)` level with the Numerov shoot: only the occupied
/// states of its valence are (`models::atom`); the others keep the tridiagonal level, which sits
/// about 1e-3 Ha from the shot one (Na 2p, Fe 3p, the empty Si 3p3/2).
fn numerov_level(case: &Case, n: usize, l: usize, kappa: i32) -> Option<f64> {
    let configuration = case
        .atom
        .occupations
        .iter()
        .filter(|s| s.2 > 0.)
        .copied()
        .collect::<Vec<_>>();
    let j = case
        .atom
        .j_states
        .iter()
        .find(|j| (j.n, j.l, j.kappa) == (n, l, kappa))?;
    (j.occupation > 0. && valence_subshells(&configuration).contains(&(n, l)))
        .then_some(j.eigenvalue)
}

/// The lowest level of a record channel's generalized problem.
fn level(
    ctx: &mandacaru_core::Context,
    dataset: &mandacaru_core::paw::record::PawDataset,
    l: usize,
    projectors: &[mandacaru_core::Buffer<f64>],
    coupling: &Array,
    overlap: &Array,
) -> f64 {
    let tables = projectors.iter().map(|p| p.as_slice()).collect::<Vec<_>>();
    lowest_level(
        ctx,
        dataset.r.as_slice(),
        dataset.v_local_screened.as_slice(),
        l,
        &tables,
        coupling.data(),
        overlap.data(),
    )
    .unwrap()
}

