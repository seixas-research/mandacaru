//! A group of ranks that cannot do the calculation raises, and never hangs: a rank that fails
//! releases the ranks waiting for it, a crystal run on the wrong group is refused by name, and a
//! crystal that cannot be split says what it cannot split. Needs `MANDACARU_PAW_PATH`.
use crate::periodic_ranks_support::{group, options, setup, setup_with};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::Error;
use mandacaru_models::hubbard_request::Request;
use mandacaru_periodic::setup::parse::SetupInput;

#[test]
fn a_rank_that_fails_in_the_self_consistent_loop_releases_the_others_with_its_error() {
    let result = group(3).run(|rank| {
        let ranks = Ranks::on(rank);
        let crystal = setup(rank.context()).build_on(ranks)?;
        // Rank 1 asks for an iteration limit no SCF accepts; the others wait for it in the
        // gather of the eigenvalues.
        let mut options = options();
        if rank.rank() == 1 {
            options.max_iterations = 0;
        }
        crystal.solve_on(ranks, &options).map(|_| ())
    });
    match result {
        Err(Error::Invalid(message)) => {
            assert!(message.contains("iteration"), "{message}");
            println!("the failing rank's error reaches the group: {message}");
        }
        other => panic!("expected the failing rank's error, got {other:?}"),
    }
}

#[test]
fn a_crystal_run_on_another_group_than_it_was_built_on_is_refused() {
    let result = group(2).run(|rank| {
        let crystal = setup(rank.context()).build_on(Ranks::on(rank))?;
        // Built for rank r of 2, solved as if it were the only rank.
        crystal.solve_on(Ranks::whole(), &options()).map(|_| ())
    });
    match result {
        Err(Error::Invalid(message)) => {
            assert!(message.contains("of 2"), "{message}");
            println!("{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn more_ranks_than_k_points_are_refused() {
    let result = group(5).run(|rank| setup(rank.context()).build_on(Ranks::on(rank)).map(|_| ()));
    match result {
        Err(Error::Invalid(message)) => {
            assert!(
                message.contains("5 ranks cannot share 4 k-points"),
                "{message}"
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn the_share_of_one_rank_cannot_become_the_ordinary_crystal_the_analyses_take() {
    // The crystal of a rank of a group is a type of its own: the only way to the `Crystal` every
    // analysis, localization and optics routine takes is `into_whole`, which refuses a share.
    let result = group(2).run(|rank| {
        let crystal = setup(rank.context()).build_on(Ranks::on(rank))?;
        crystal.into_whole().map(|_| ())
    });
    match result {
        Err(Error::Unsupported(message)) => {
            assert!(message.contains("needs every k-point"), "{message}");
            assert!(message.contains("of 4"), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_group_of_one_rank_hands_back_the_ordinary_crystal() {
    // The crystal of a group of one rank holds every point: it is the ordinary crystal, and it
    // solves as one.
    let converged = group(1)
        .run(|rank| {
            let whole = setup(rank.context())
                .build_on(Ranks::on(rank))?
                .into_whole()?;
            assert_eq!(whole.points.len(), 4);
            Ok(whole.solve(&options())?.converged)
        })
        .unwrap();
    assert_eq!(converged, vec![true]);
}

/// A group of two asked to build the cell of `library` after `change`: the message of the
/// refusal, which must be an `Unsupported`.
fn refusal(library: &str, change: impl Fn(&mut SetupInput) + Sync) -> String {
    let result = group(2).run(|rank| {
        setup_with(rank.context(), library, |input| change(input))
            .build_on(Ranks::on(rank))
            .map(|_| ())
    });
    match result {
        Err(Error::Unsupported(message)) => message,
        other => panic!("expected the feature to be refused by name, got {other:?}"),
    }
}

fn names(message: &str, feature: &str) {
    assert!(message.starts_with(feature), "{message}");
    assert!(message.contains("group of ranks"), "{message}");
    assert!(message.contains("scalar semilocal"), "{message}");
}

#[test]
fn a_spin_orbit_crystal_is_refused_by_name_on_more_than_one_rank() {
    let message = refusal("lda-fr", |input| {
        input.spinor = true;
        input.spin = false;
    });
    names(&message, "a spin-orbit crystal");
}

#[test]
fn a_dft_plus_u_crystal_is_refused_by_name_on_more_than_one_rank() {
    let message = refusal("lda-sr", |input| {
        input.hubbard_u = Some(Request::parse(r#"{"C": {"l": "p", "U": 1.0}}"#).unwrap());
    });
    names(&message, "DFT+U");
}

#[test]
fn a_hybrid_functional_is_refused_by_name_on_more_than_one_rank() {
    let message = refusal("pbe-sr", |input| input.functional = "hse06".into());
    names(&message, "a hybrid functional");
}

#[test]
fn a_meta_gga_is_refused_by_name_on_more_than_one_rank() {
    let message = refusal("pbe-sr", |input| input.functional = "r2scan".into());
    names(&message, "a meta-GGA");
}
