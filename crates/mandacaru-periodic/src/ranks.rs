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
use mandacaru_math::{Context, Error, Reservation, Result, C64};
use mandacaru_transport::{unit_range, Transport};
use std::ops::Range;

/// The crystal one rank of a group built ([`crate::setup::PeriodicSetup::build_on`]): the matrices
/// of the k-points of its share, placeholders for the others'.
///
/// It is a type of its own, with no way to reach the [`Crystal`] inside, so that no routine that
/// visits every k-point (the analyses, the localization, the unfolding, the optics) can be handed
/// a share and compute another crystal without a symptom: the three things that run on a share are
/// its methods and [`Response::breakdown_on`] and [`Response::stress_on`]. A group of one rank
/// holds every point and [`Distributed::into_whole`] gives the ordinary crystal back.
pub struct Distributed {
    crystal: Crystal,
}

impl Distributed {
    pub(crate) fn new(crystal: Crystal) -> Self {
        Self { crystal }
    }

    pub(crate) fn crystal(&self) -> &Crystal {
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

    /// The self-consistent state of the crystal on the group `ranks` it was built on: every rank
    /// holds the result of one process for everything that is replicated (the energies, the
    /// eigenvalues and occupations of every point, the density, the potentials, the moments),
    /// bit for bit (see [`Crystal::solve`]), and the bands of its own points only. Several ranks
    /// run scalar, semilocal crystals with no DFT+U, shifts or exchange; any other raises, as
    /// does a group other than the one the crystal was built on.
    pub fn solve_on(&self, ranks: Ranks<'_>, options: &Options) -> Result<SharedState> {
        self.crystal.solve_on(ranks, options).map(SharedState::new)
    }

    /// The force and stress engine of this crystal, to be run with
    /// [`Response::breakdown_on`] and [`Response::stress_on`].
    pub fn response(&self) -> Result<Response> {
        Response::new(&self.crystal)
    }

    /// The ordinary crystal of a group of one rank, which holds every k-point. A rank of a larger
    /// group raises: its crystal has no matrices for the other ranks' points, so a routine that
    /// visits every point would calculate another crystal without any other symptom.
    pub fn into_whole(self) -> Result<Crystal> {
        self.crystal
            .require_whole("a routine that visits every k-point")?;
        Ok(self.crystal)
    }
}

/// The self-consistent state of one rank of a split crystal: what every rank holds alike (the
/// energies, the Fermi level, the eigenvalues and occupations of every point, the density, the
/// potentials and the moments), and the bands of the rank's own points. It is not a
/// [`PeriodicResult`]: a result of a whole crystal holds the bands of every point, which this rank
/// does not, so its type offers the replicated numbers and hands the rest to the force and stress
/// engines only ([`Response::breakdown_on`], [`Response::stress_on`]).
pub struct SharedState {
    result: PeriodicResult,
}

impl SharedState {
    fn new(result: PeriodicResult) -> Self {
        Self { result }
    }

    /// The result the force and stress engines differentiate, with the bands of the points this
    /// rank owns.
    pub(crate) fn result(&self) -> &PeriodicResult {
        &self.result
    }

    pub fn converged(&self) -> bool {
        self.result.converged
    }

    /// The total energy, Hartree.
    pub fn energy(&self) -> f64 {
        self.result.energy
    }

    /// The free energy (the energy less the smearing entropy), Hartree.
    pub fn free_energy(&self) -> f64 {
        self.result.free_energy
    }

    pub fn fermi(&self) -> f64 {
        self.result.fermi
    }

    pub fn terms(&self) -> &[f64; 5] {
        &self.result.terms
    }

    pub fn history(&self) -> &[Iteration] {
        &self.result.history
    }

    /// The eigenvalues of every `(spin, k-point)`, in the order `spin * nk + k`.
    pub fn eigenvalues(&self) -> &[Vec<f64>] {
        &self.result.eigenvalues
    }

    /// The occupations of every `(spin, k-point)`, in the order `spin * nk + k`.
    pub fn occupations(&self) -> &[Vec<f64>] {
        &self.result.occupations
    }

    pub fn density(&self) -> &[f64] {
        self.result.density.as_slice()
    }

    pub fn potential(&self) -> &[f64] {
        self.result.potential.as_slice()
    }

    pub fn moments(&self) -> &[C64] {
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
pub(crate) struct Share {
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
        Self::of(0, 1, total)
    }

    /// The block of rank `rank` of `size` ranks.
    pub fn of(rank: usize, size: usize, total: usize) -> Self {
        Self {
            rank,
            size,
            points: unit_range(total, rank, size),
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
}

/// The group of ranks a calculation runs on: a transport, or none (one process, no
/// communication: every operation is then the serial loop with nothing to exchange).
#[derive(Clone, Copy)]
pub struct Ranks<'a> {
    group: Option<&'a dyn Transport>,
}

impl<'a> Ranks<'a> {
    /// One process.
    pub fn whole() -> Self {
        Self { group: None }
    }

    /// The ranks of `group`, this being one of them.
    pub fn on(group: &'a dyn Transport) -> Self {
        Self { group: Some(group) }
    }

    pub fn rank(&self) -> usize {
        self.group.map_or(0, |g| g.rank())
    }

    pub fn size(&self) -> usize {
        self.group.map_or(1, |g| g.size())
    }

    pub fn is_whole(&self) -> bool {
        self.size() == 1
    }

    /// The context of this rank: its own budget and pool. `None` for one process, which runs on
    /// the context of the object it calculates.
    pub(crate) fn context(&self) -> Option<&'a Context> {
        self.group.map(|g| g.context())
    }

    /// The share of `total` k-points this rank owns.
    pub(crate) fn share(&self, total: usize) -> Share {
        Share::of(self.rank(), self.size(), total)
    }

    /// Refuses a crystal built for another rank or another group size than this one.
    pub(crate) fn agree(&self, share: &Share) -> Result<()> {
        if (share.rank, share.size) != (self.rank(), self.size()) {
            return Err(Error::Invalid(format!(
                "this crystal holds the k-points of rank {} of {}; it was run on rank {} of {}: \
                 build it and solve it on the same group",
                share.rank,
                share.size,
                self.rank(),
                self.size()
            )));
        }
        Ok(())
    }

    /// Holds `numbers` numbers of a payload this rank is about to build or receive (a packed
    /// accumulator, a gathered list) from its own context; `None` for one process, which holds
    /// no payload.
    pub(crate) fn hold(&self, numbers: usize) -> Result<Option<Reservation>> {
        match self.group.filter(|g| g.size() > 1) {
            Some(group) => {
                let bytes = numbers
                    .checked_mul(std::mem::size_of::<f64>())
                    .ok_or(Error::Overflow)?;
                Ok(Some(group.context().reserve(bytes)?))
            }
            None => Ok(None),
        }
    }

    /// Collective: whether every rank answers yes. One process: its own answer, with no message.
    /// A decision the ranks must take alike (whether to start a second attempt) goes through
    /// here, between two operations that every rank reaches in the same order, never from an
    /// error path in the middle of an operation: a message posted there would be read by a peer
    /// waiting inside another operation as that operation's.
    pub(crate) fn all_of(&self, yes: bool) -> Result<bool> {
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Ok(yes);
        };
        let answers = group.all_gather(&[f64::from(u8::from(yes))])?;
        Ok(answers.iter().all(|a| a.first() == Some(&1.0)))
    }

    /// Collective: whether the group starts a repeated attempt. One process starts it (it decides
    /// by trying, and keeps the first attempt if the repeat does not fit). A group starts it only
    /// if every rank says it has the room, asked of `room` here, where every rank is between two
    /// operations; a rank whose `room` raises ends the group with that error, and a rank without
    /// room makes every rank decline, so the ranks return the first attempt alike.
    pub(crate) fn repeat_together(&self, room: impl FnOnce() -> Result<bool>) -> Result<bool> {
        if self.is_whole() {
            return Ok(true);
        }
        self.all_of(room()?)
    }

    /// Collective: `flag`, which every rank must hold alike (a value each rank derives from
    /// replicated data, like whether an SCF converged); ranks that differ raise, naming the
    /// quantity and the ranks on each side, instead of taking different branches.
    pub(crate) fn same(&self, flag: bool, what: &str) -> Result<bool> {
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Ok(flag);
        };
        let answers = group.all_gather(&[f64::from(u8::from(flag))])?;
        let yes: Vec<usize> = (0..answers.len())
            .filter(|&r| answers[r].first() == Some(&1.0))
            .collect();
        if !yes.is_empty() && yes.len() != answers.len() {
            return Err(Error::Invalid(format!(
                "the ranks disagree on {what}: ranks {yes:?} say yes, the others say no"
            )));
        }
        Ok(flag)
    }

    /// `work` runs on one accumulator rank after rank, in rank order, and every rank ends with the
    /// final accumulator ([`Transport::fold_in_rank_order`]); one process runs `work` once.
    pub(crate) fn fold(
        &self,
        state: &mut [f64],
        work: &mut dyn FnMut(&mut [f64]) -> Result<()>,
    ) -> Result<()> {
        match self.group {
            Some(group) if group.size() > 1 => group.fold_in_rank_order(state, work),
            _ => work(state),
        }
    }

    /// The `units` units of `len` numbers of every rank, in unit order, on every rank, from this
    /// rank's own `local` (its share's points when the units are k-points). The caller folds
    /// them in that order.
    pub(crate) fn gather(&self, units: usize, len: usize, local: &[f64]) -> Result<Vec<f64>> {
        match self.group {
            Some(group) if group.size() > 1 => group.gather_units(units, len, local),
            _ => {
                if units.checked_mul(len) != Some(local.len()) {
                    return Err(Error::Invalid(format!(
                        "one process holds {units} units of {len} numbers, not {} numbers",
                        local.len()
                    )));
                }
                Ok(local.to_vec())
            }
        }
    }

    /// The numbers of every `(spin, k-point)` task, `len` per task, from the tasks this rank owns
    /// (`own`: spin-major, its points within a spin), as the `spins * total` tasks of the whole
    /// crystal in the order `spin * total + k`. A copy of the whole list, on every rank.
    pub(crate) fn gather_tasks(
        &self,
        share: &Share,
        spins: usize,
        len: usize,
        own: &[f64],
    ) -> Result<Vec<f64>> {
        let own_tasks = spins * share.points.len();
        if own.len() != own_tasks * len {
            return Err(Error::Invalid(format!(
                "this rank owns {own_tasks} (spin, k-point) tasks of {len} numbers; it passed {} \
                 numbers",
                own.len()
            )));
        }
        let Some(group) = self.group.filter(|g| g.size() > 1) else {
            return Ok(own.to_vec());
        };
        let total = share.total;
        let _held = group
            .context()
            .reserve((2 * spins * total * len).saturating_mul(std::mem::size_of::<f64>()))?;
        let parts = group.all_gather(own)?;
        let mut all = vec![0.0; spins * total * len];
        for (rank, part) in parts.iter().enumerate() {
            let points = unit_range(total, rank, group.size());
            if part.len() != spins * points.len() * len {
                return Err(Error::Invalid(format!(
                    "rank {rank} sent {} numbers for its (spin, k-point) tasks; {} expected",
                    part.len(),
                    spins * points.len() * len
                )));
            }
            for s in 0..spins {
                for (j, k) in points.clone().enumerate() {
                    let from = (s * points.len() + j) * len;
                    let to = (s * total + k) * len;
                    all[to..to + len].copy_from_slice(&part[from..from + len]);
                }
            }
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mandacaru_transport::InProcess;

    fn group(ranks: usize) -> InProcess {
        InProcess::new(ranks, 1 << 30).unwrap()
    }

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
    fn a_decision_every_rank_takes_alike_is_no_when_one_rank_says_no() {
        for ranks in [2usize, 3, 4] {
            for no in 0..ranks {
                let answers = group(ranks)
                    .run(|rank| Ranks::on(rank).all_of(rank.rank() != no))
                    .unwrap();
                assert!(
                    answers.iter().all(|a| !a),
                    "{ranks} ranks, rank {no} says no"
                );
            }
            let yes = group(ranks)
                .run(|rank| Ranks::on(rank).all_of(true))
                .unwrap();
            assert!(yes.iter().all(|a| *a));
        }
    }

    #[test]
    fn one_process_decides_alone_and_sends_nothing() {
        let ranks = Ranks::whole();
        assert!(ranks.all_of(true).unwrap());
        assert!(!ranks.all_of(false).unwrap());
        assert!(ranks.same(true, "a flag").unwrap());
        assert!(!ranks.same(false, "a flag").unwrap());
        let traffic = group(1)
            .run(|rank| {
                let ranks = Ranks::on(rank);
                ranks.all_of(false)?;
                ranks.same(true, "a flag")?;
                Ok(rank.traffic())
            })
            .unwrap();
        assert_eq!(traffic[0].messages_sent, 0);
    }

    #[test]
    fn ranks_that_disagree_on_a_flag_raise_naming_it() {
        let result =
            group(3).run(|rank| Ranks::on(rank).same(rank.rank() == 1, "whether it converged"));
        match result {
            Err(Error::Invalid(message)) => {
                assert!(message.contains("whether it converged"), "{message}");
                assert!(message.contains("[1]"), "{message}");
            }
            other => panic!("expected the disagreement to be named, got {other:?}"),
        }
        let alike = group(3)
            .run(|rank| Ranks::on(rank).same(true, "whether it converged"))
            .unwrap();
        assert_eq!(alike, vec![true; 3]);
    }

    #[test]
    fn a_rank_that_fails_before_the_decision_releases_the_others_with_its_error() {
        let result = group(3).run(|rank| {
            if rank.rank() == 2 {
                return Err(Error::Budget {
                    requested: 2,
                    available: 1,
                });
            }
            Ranks::on(rank).all_of(true)
        });
        assert!(matches!(result, Err(Error::Budget { .. })), "{result:?}");
    }

    #[test]
    fn the_repeat_starts_only_if_every_rank_has_the_room_and_one_process_starts_it_alone() {
        assert!(Ranks::whole().repeat_together(|| Ok(false)).unwrap());
        for ranks in 2..=4 {
            for none in 0..ranks {
                let answers = group(ranks)
                    .run(|rank| Ranks::on(rank).repeat_together(|| Ok(rank.rank() != none)))
                    .unwrap();
                assert_eq!(
                    answers,
                    vec![false; ranks],
                    "{ranks} ranks, rank {none} has no room"
                );
            }
            let roomy = group(ranks)
                .run(|rank| Ranks::on(rank).repeat_together(|| Ok(true)))
                .unwrap();
            assert_eq!(roomy, vec![true; ranks]);
        }
    }

    #[test]
    fn a_rank_whose_room_check_raises_ends_the_group_with_its_error_and_the_others_never_hang() {
        let result = group(3).run(|rank| {
            Ranks::on(rank).repeat_together(|| {
                if rank.rank() == 1 {
                    Err(Error::Budget {
                        requested: 7,
                        available: 3,
                    })
                } else {
                    Ok(true)
                }
            })
        });
        match result {
            Err(Error::Budget {
                requested,
                available,
            }) => assert_eq!((requested, available), (7, 3)),
            other => panic!("expected the squeezed rank's budget error, got {other:?}"),
        }
    }

    #[test]
    fn a_payload_held_from_a_rank_is_given_back_and_one_process_holds_none() {
        assert!(Ranks::whole().hold(10).unwrap().is_none());
        let used = group(2)
            .run(|rank| {
                let ranks = Ranks::on(rank);
                let held = ranks.hold(100)?.expect("a group holds its payloads");
                assert_eq!(held.bytes(), 800);
                assert_eq!(rank.context().memory_used(), 800);
                drop(held);
                Ok(rank.context().memory_used())
            })
            .unwrap();
        assert_eq!(used, vec![0, 0]);
    }
}
