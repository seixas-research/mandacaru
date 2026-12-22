//! A crystal calculation spread over ranks: which k-points a rank owns, and the two ordered
//! operations that keep every sum over k-points a fixed-order fold.
//!
//! The k-points are the units of the distribution. Rank `r` of `p` owns the contiguous block
//! `unit_range(nk, r, p)` of the `nk` points of the crystal (the first `nk % p` ranks one more):
//! it forms their matrices at setup, diagonalizes them at both spin channels and holds their
//! states, so the matrices a rank reserves fall with its share. Both spin channels of a point
//! stay on the rank that owns the point: they share its Bloch samples, which dominate the memory
//! of a point, and splitting the channels would hold those twice.
//!
//! **The sums keep their bits.** Every sum over the k-points of the single-process route is a
//! fold in the order of the points (a running accumulator that each point adds to, element by
//! element). The fixed tree of `Transport::sum_units` would regroup its additions and change the
//! bits of every caller, so a distributed run reproduces the fold instead, in one of two ways
//! ([`Ranks::gather`], [`Ranks::fold`]): the terms a point forms alone (a band energy, a `p x p`
//! block) are gathered raw and folded by every rank in point order, and the accumulators the
//! points add into (the density on the grid, the contraction of the forces and the stress) pass
//! from rank to rank, each rank continuing the loop where the previous one stopped. The
//! expensive work of a point (its matrices, its eigenproblem, the derivative data of its force)
//! is done by its owner in parallel with the others; only the accumulation waits for its turn,
//! and what it computes are the serial loop's floating-point operations, so the result is the
//! single-process one at any rank count.
use crate::{response::Response, solver::Iteration, Crystal, Options, PeriodicResult};
use mandacaru_communications::Ranks;
use crate::real::PeriodicReal;
use mandacaru_math::{Error, Result};
use num_complex::Complex;
use std::ops::Range;

/// The crystal one rank of a group built ([`crate::setup::PeriodicSetup::build_on`]): the matrices
/// of the k-points of its share, placeholders for the others'.
///
/// It is a type of its own, with no way to reach the [`Crystal`] inside, so that no routine that
/// visits every k-point (the analyses, the localization, the unfolding, the optics) can be handed
/// a share and compute another crystal without a symptom: the three things that run on a share are
/// its methods and [`Response::breakdown_on`] and [`Response::stress_on`]. A group of one rank
/// holds every point and [`Distributed::into_whole`] gives the ordinary crystal back.
pub struct Distributed<R: PeriodicReal = f64> {
    crystal: Crystal<R>,
}

impl<R: PeriodicReal> Distributed<R> {
    pub(crate) fn new(crystal: Crystal<R>) -> Self {
        Self { crystal }
    }

    pub(crate) fn crystal(&self) -> &Crystal<R> {
        &self.crystal
    }

    /// Refuses, by the name of the feature, a crystal the k-point split does not run, on a group
    /// of more than one rank.
    pub(crate) fn require_splittable(&self, ranks: Ranks<'_>) -> Result<()> {
        if ranks.is_whole() {
            return Ok(());
        }
        let c = &self.crystal;
        refuse_on_group(Features {
            spinor: c.spinor,
            hubbard: c.hubbard.as_ref().is_some_and(|h| h.is_active()),
            hybrid: c.screened_exchange()?.is_some(),
            meta_gga: mandacaru_models::functional(&c.functional)?.requires_tau,
            shifts: false,
        })
    }

    /// The force and stress engine of this crystal, to be run with
    /// [`Response::breakdown_on`] and [`Response::stress_on`].
    pub fn response(&self) -> Result<Response<R>>
    where
        Complex<R>: mandacaru_math::archive::Scalar,
    {
        Response::new(&self.crystal)
    }

    /// What every rank holds alike of the crystal: its functional, precision, spin channels, the
    /// k-points with their weights and the grid. Only this description is read from it: the
    /// matrices of the points of other ranks are placeholders, so no routine that visits every
    /// point may run on it (an interface that views the numbers of the run reads the description,
    /// never calls the analyses).
    pub fn replicated(&self) -> &Crystal<R> {
        &self.crystal
    }

    /// The ordinary crystal of a group of one rank, which holds every k-point. A rank of a larger
    /// group raises: its crystal has no matrices for the other ranks' points, so a routine that
    /// visits every point would calculate another crystal without any other symptom.
    pub fn into_whole(self) -> Result<Crystal<R>> {
        self.crystal
            .require_whole("a routine that visits every k-point")?;
        Ok(self.crystal)
    }
}

#[allow(private_bounds)]
impl<R: crate::solver::scalar::Scf> Distributed<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// The self-consistent state of the crystal on the group `ranks` it was built on: every rank
    /// holds the result of one process for everything that is replicated (the energies, the
    /// eigenvalues and occupations of every point, the density, the potentials, the moments),
    /// bit for bit (see [`Crystal::solve`]), and the bands of its own points only. Several ranks
    /// run scalar, semilocal crystals with no DFT+U, shifts or exchange; any other raises, as
    /// does a group other than the one the crystal was built on.
    pub fn solve_on(&self, ranks: Ranks<'_>, options: &Options) -> Result<SharedState<R>> {
        self.crystal.solve_on(ranks, options).map(SharedState::new)
    }

    /// [`Distributed::solve_on`] that writes a checkpoint every few iterations and continues
    /// from one when the schedule names it ([`Crystal::solve_checkpointed`]). Rank 0 writes the
    /// file and receives the eigenvectors of the other ranks' points to do so; every rank reads
    /// the file it resumes from, whatever the rank count that wrote it.
    pub fn solve_checkpointed_on(
        &self,
        ranks: Ranks<'_>,
        options: &Options,
        schedule: &mandacaru_math::checkpoint::Schedule,
    ) -> Result<SharedState<R>> {
        self.crystal
            .solve_checkpointed_on(ranks, options, schedule)
            .map(SharedState::new)
    }
}

/// The self-consistent state of one rank of a split crystal: what every rank holds alike (the
/// energies, the Fermi level, the eigenvalues and occupations of every point, the density, the
/// potentials and the moments), and the bands of the rank's own points. It is not a
/// [`PeriodicResult`]: a result of a whole crystal holds the bands of every point, which this rank
/// does not, so its type offers the replicated numbers and hands the rest to the force and stress
/// engines only ([`Response::breakdown_on`], [`Response::stress_on`]).
pub struct SharedState<R: PeriodicReal = f64> {
    result: PeriodicResult<R>,
}

impl<R: PeriodicReal> SharedState<R> {
    fn new(result: PeriodicResult<R>) -> Self {
        Self { result }
    }

    /// The result the force and stress engines differentiate, with the bands of the points this
    /// rank owns.
    pub(crate) fn result(&self) -> &PeriodicResult<R> {
        &self.result
    }

    pub fn converged(&self) -> bool {
        self.result.converged
    }

    /// The total energy, Hartree.
    pub fn energy(&self) -> R {
        self.result.energy
    }

    /// The free energy (the energy less the smearing entropy), Hartree.
    pub fn free_energy(&self) -> R {
        self.result.free_energy
    }

    pub fn fermi(&self) -> R {
        self.result.fermi
    }

    pub fn terms(&self) -> &[R; 5] {
        &self.result.terms
    }

    /// The energy extrapolated to zero smearing width, Hartree.
    pub fn extrapolated_energy(&self) -> R {
        self.result.extrapolated_energy
    }

    /// The total magnetization, in Bohr magnetons.
    pub fn magnetization(&self) -> R {
        self.result.magnetization
    }

    /// The spin-orbit energy of a spinor crystal; `None` on a scalar one.
    pub fn spin_orbit_energy(&self) -> Option<R> {
        self.result.spin_orbit_energy
    }

    /// The options the self-consistent field ran with.
    pub fn options(&self) -> &Options {
        &self.result.options
    }

    /// The electrons of each spin channel, from the occupations and weights every rank holds
    /// alike, on the crystal `d` the state was solved on.
    pub fn electron_counts(&self, d: &Distributed<R>) -> Result<[f64; 2]> {
        self.result.electron_counts(d.replicated())
    }

    pub fn history(&self) -> &[Iteration] {
        &self.result.history
    }

    /// The eigenvalues of every `(spin, k-point)`, in the order `spin * nk + k`.
    pub fn eigenvalues(&self) -> &[Vec<R>] {
        &self.result.eigenvalues
    }

    /// The occupations of every `(spin, k-point)`, in the order `spin * nk + k`.
    pub fn occupations(&self) -> &[Vec<R>] {
        &self.result.occupations
    }

    pub fn density(&self) -> &[R] {
        self.result.density.as_slice()
    }

    pub fn potential(&self) -> &[R] {
        self.result.potential.as_slice()
    }

    pub fn moments(&self) -> &[Complex<R>] {
        self.result.moments.as_slice()
    }
}

/// What a crystal run on a group of ranks asks for, of the features the split does not run.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Features {
    pub spinor: bool,
    pub hubbard: bool,
    pub hybrid: bool,
    pub meta_gga: bool,
    pub shifts: bool,
}

/// The one refusal of the k-point split: a group of ranks runs scalar, semilocal crystals with no
/// DFT+U and no shift operators; any other feature raises, by its name, wherever the crystal
/// enters (its build, its SCF, its force and stress).
pub(crate) fn refuse_on_group(features: Features) -> Result<()> {
    let refused = if features.spinor {
        Some("a spin-orbit crystal")
    } else if features.hubbard {
        Some("DFT+U")
    } else if features.hybrid {
        Some("a hybrid functional")
    } else if features.meta_gga {
        Some("a meta-GGA")
    } else if features.shifts {
        Some("shift operators")
    } else {
        None
    };
    match refused {
        Some(what) => Err(Error::Unsupported(format!(
            "{what} is not run on a group of ranks: only scalar semilocal crystals split their \
             k-points"
        ))),
        None => Ok(()),
    }
}

/// The k-points of a crystal one rank holds: the block `points` of the `total` points of the
/// crystal, and the position of the rank in its group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Share {
    pub rank: usize,
    pub size: usize,
    /// The first and one past the last k-point this rank owns.
    pub points: Range<usize>,
    /// The k-points of the whole crystal.
    pub total: usize,
}

impl Share {
    /// Every point of `total`, on the only rank.
    pub fn whole(total: usize) -> Self {
        Self::on(Ranks::whole(), total)
    }

    /// The block of the `total` points rank `ranks` owns.
    pub fn on(ranks: Ranks<'_>, total: usize) -> Self {
        let (rank, size) = ranks.position();
        Self {
            rank,
            size,
            points: ranks.block(0..total),
            total,
        }
    }

    /// Whether this rank holds every point.
    pub fn is_whole(&self) -> bool {
        self.size == 1
    }

    /// Whether point `k` is this rank's.
    pub fn owns(&self, k: usize) -> bool {
        self.points.contains(&k)
    }

    /// Refuses a crystal built for another rank or another group size than `ranks`.
    pub fn agree(&self, ranks: Ranks<'_>) -> Result<()> {
        if (self.rank, self.size) != ranks.position() {
            return Err(Error::Invalid(format!(
                "this crystal holds the k-points of rank {} of {}; it was run on rank {} of {}: \
                 build it and solve it on the same group",
                self.rank,
                self.size,
                ranks.rank(),
                ranks.size()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mandacaru_communications::InProcess;

    #[test]
    fn every_feature_the_split_does_not_run_is_refused_by_its_name() {
        let cases = [
            (
                Features {
                    spinor: true,
                    ..Default::default()
                },
                "a spin-orbit crystal",
            ),
            (
                Features {
                    hubbard: true,
                    ..Default::default()
                },
                "DFT+U",
            ),
            (
                Features {
                    hybrid: true,
                    ..Default::default()
                },
                "a hybrid functional",
            ),
            (
                Features {
                    meta_gga: true,
                    ..Default::default()
                },
                "a meta-GGA",
            ),
            (
                Features {
                    shifts: true,
                    ..Default::default()
                },
                "shift operators",
            ),
        ];
        for (features, name) in cases {
            match refuse_on_group(features) {
                Err(Error::Unsupported(message)) => {
                    assert!(message.starts_with(name), "{message}");
                    assert!(message.contains("group of ranks"), "{message}");
                }
                other => panic!("{name}: expected a refusal, got {other:?}"),
            }
        }
        assert!(refuse_on_group(Features::default()).is_ok());
    }

    #[test]
    fn a_table_not_formed_yet_is_formed_alone_by_one_process_and_refused_to_a_group() {
        use crate::setup::projection_table::Formation;
        let ranks = Ranks::whole();
        assert!(Formation::Lazy.permits(1, "a table").is_ok());
        assert!(Formation::Together(ranks).permits(1, "a table").is_ok());
        assert!(Formation::Together(ranks).permits(4, "a table").is_ok());
        match Formation::Lazy.permits(4, "the sphere table") {
            Err(Error::Invalid(message)) => {
                assert!(message.starts_with("the sphere table"), "{message}");
                assert!(message.contains("4 ranks"), "{message}");
            }
            other => panic!("a lazy request on a group must raise, got {other:?}"),
        }
    }

    #[test]
    fn the_shares_of_a_group_cover_the_points_and_a_share_agrees_only_with_its_own_group() {
        assert_eq!(Share::whole(5).points, 0..5);
        assert!(Share::whole(5).agree(Ranks::whole()).is_ok());
        let shares = InProcess::new(3, 1 << 30)
            .unwrap()
            .run(|rank| {
                let ranks = Ranks::on(rank);
                let share = Share::on(ranks, 8);
                assert!(share.agree(ranks).is_ok());
                match Share::whole(8).agree(ranks) {
                    Err(Error::Invalid(message)) => {
                        assert!(message.contains("build it and solve it"), "{message}")
                    }
                    other => panic!("a whole share on a group must raise, got {other:?}"),
                }
                Ok(share)
            })
            .unwrap();
        let blocks: Vec<_> = shares.iter().map(|s| s.points.clone()).collect();
        assert_eq!(blocks, vec![0..3, 3..6, 6..8]);
        assert!(shares.iter().all(|s| s.total == 8 && !s.is_whole()));
        assert!(shares[1].owns(3) && !shares[1].owns(6));
    }
}
