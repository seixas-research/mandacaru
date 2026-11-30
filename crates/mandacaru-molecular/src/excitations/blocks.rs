//! The irreps of excitations, and the solve of a response problem one irrep at a time.
//!
//! The canonical orbitals of a response operator are labeled in an Abelian subgroup of the
//! molecule's point group ([`OrbitalIrreps::of_frames`]); the irrep of the excitation `i -> a` is
//! the product of the two orbital irreps. A response operator is a function of the reference
//! alone, so it commutes with the point group and does not couple transitions of different irreps:
//! its matrix is block diagonal in the irrep of the transition. Two things follow, and they are
//! separate on purpose:
//!
//! * the **label** of a root is the irrep its amplitudes live in, read from the amplitudes
//!   whichever way the root was solved (the weight `X^2 - Y^2` of the transitions of each irrep);
//!   a root whose weight outside its dominant irrep exceeds [`IRREP_PURITY`] is `"mixed"` (a
//!   degenerate multiplet whose frame the solver chose arbitrarily across irreps, or an operator
//!   that does not conserve the group);
//! * the **blocked solve** runs the same Davidson solver on each irrep's transitions, on an
//!   operator built from only that irrep's orbital pairs ([`Restrict`]: the grid passes, the PAW
//!   and Coulomb factor contractions and the exchange run over the block's pairs, never over a
//!   vector of the full dimension), and merges the roots by energy. It is the same calculation: it
//!   needs the orbitals to have signatures and the operator to keep every vector in the block of
//!   its input, which it measures before the solve ([`BLOCK_LEAKAGE`]).
//!
//! What blocking does not shrink is stated, not hidden: the Hartree potential and the
//! exchange-correlation kernel are one pass over the whole grid per trial vector, and the
//! operators that have a term with no pair-restricted form (a meta-GGA kernel, +U, the spin
//! polarization of a screened hybrid) are not blocked.
//!
//! [`Blocking`] decides what a molecule that cannot be blocked gets: `Auto` solves every
//! transition at once and says why in the record, `Required` refuses by name, `Off` never blocks.
//! The labels do not fail a request for being unreadable: a memory budget with no room for them and
//! a refusal of the geometry come back as unlabeled roots, with the reason in the record. An
//! interruption, an allocation failure or a kernel fault is not a property of the labels and
//! propagates ([`partition`]).
use super::restricted::{apply, Part};
use super::{
    check_count, invalid, solve, Blocking, Operator, Request, Restrict, Solved, DEGENERATE_ROOTS,
};
use crate::{irreps::OrbitalIrreps, MolecularIntegrals};
use mandacaru_math::{Error, Result};
use nalgebra::DMatrix;

/// The weight of a root's amplitudes outside its dominant irrep, relative to the whole, above
/// which the root has no label (`"mixed"`). The Davidson residual tolerance (default `1e-5`)
/// leaves an impurity amplitude of about the residual over the gap to the next root, a weight of
/// about `1e-9`, so a root that is pure in exact arithmetic passes with room; a root mixed across
/// irreps by a degenerate multiplet carries order one.
pub const IRREP_PURITY: f64 = 1e-6;

/// The largest difference between the whole operator and its restricted blocks, on a probe vector
/// that has weight in every block, relative to the whole operator's output, at which a blocked
/// solve is still the unblocked calculation. An off-block part `e` moves a root by about `e^2`
/// over the gap, below `1e-10` Ha for this value.
pub const BLOCK_LEAKAGE: f64 = 1e-6;

/// The label of a root whose amplitudes lie in more than one irrep.
pub const MIXED: &str = "mixed";

/// What an excitation request found out about the point group: the irreps of the roots, and
/// whether the solve ran by irrep.
#[derive(Clone, Debug)]
pub struct ExcitationSymmetry {
    /// The Abelian subgroup the orbitals were labeled in (`"C2v"`, `"D2h"`, ...); empty when
    /// there are no labels.
    pub subgroup: String,
    /// The irreps of the subgroup that hold occupied-to-empty transitions, with how many each.
    pub transitions: Vec<(String, usize)>,
    /// The irrep of each root kept ([`MIXED`] when the amplitudes lie in more than one); empty when
    /// there are no labels.
    pub labels: Vec<String>,
    /// For each root, the weight of its amplitudes outside its dominant irrep, relative to the
    /// whole (zero for a blocked solve).
    pub impurity: Vec<f64>,
    /// Whether the roots were solved one irrep at a time.
    pub blocked: bool,
    /// Why there are no labels, or why the solve was not blocked.
    pub reason: Option<String>,
}

impl ExcitationSymmetry {
    /// The record of a request with no irreps, with the reason.
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            subgroup: String::new(),
            transitions: Vec::new(),
            labels: Vec::new(),
            impurity: Vec::new(),
            blocked: false,
            reason: Some(reason.into()),
        }
    }

    /// Whether the roots carry irrep labels.
    pub fn labeled(&self) -> bool {
        !self.subgroup.is_empty()
    }

    /// The one line of the run log and the result view: the subgroup, the irreps that hold
    /// transitions with their counts, and how the solve ran.
    pub fn summary(&self) -> String {
        if !self.labeled() {
            return format!(
                "unavailable ({})",
                self.reason.as_deref().unwrap_or("no reason recorded")
            );
        }
        let held: Vec<String> = self
            .transitions
            .iter()
            .map(|(name, count)| format!("{name} {count}"))
            .collect();
        let how = match (self.blocked, &self.reason) {
            (true, _) => "solved by irrep".to_string(),
            (false, Some(reason)) => format!("not blocked: {reason}"),
            (false, None) => "not blocked".to_string(),
        };
        format!(
            "{} ({}); {how}; transitions per irrep: {}",
            self.subgroup,
            if self.blocked {
                "exact blocks"
            } else {
                "labels only"
            },
            held.join(", ")
        )
    }
}

/// The occupied and empty orbitals of one spin channel of a response operator: the canonical
/// orbitals (columns, orthonormal frame, ascending energy) and their counts. The operator's
/// transitions run over its frames in order, each `i * empty + a`.
pub(crate) struct Frame<'a> {
    pub(crate) orbitals: &'a DMatrix<f64>,
    pub(crate) occupied: usize,
    pub(crate) empty: usize,
}

/// The irreps of the transitions of an operator.
pub(super) struct Partition {
    subgroup: String,
    /// The name of the irrep of each signature, by signature bits.
    names: Vec<String>,
    /// The signature bits of the irrep of each transition.
    bits: Vec<usize>,
}

impl Partition {
    /// The irreps that hold transitions, by ascending signature bits, each with its transitions in
    /// ascending order.
    fn groups(&self) -> Vec<(usize, Vec<usize>)> {
        let mut out: Vec<(usize, Vec<usize>)> = Vec::new();
        for (transition, &bits) in self.bits.iter().enumerate() {
            match out.iter_mut().find(|(b, _)| *b == bits) {
                Some((_, members)) => members.push(transition),
                None => out.push((bits, vec![transition])),
            }
        }
        out.sort_by_key(|(bits, _)| *bits);
        out
    }
}

/// The reason an error of reading the orbital irreps leaves a request unlabeled, or the error
/// itself. The labels are an addition to roots a calculation already computes, so a memory budget
/// with no room for them and a refusal of the geometry (`Invalid`, `Unsupported`) are reasons in
/// the record; an interruption, an allocation failure, a kernel fault or anything else is not a
/// property of the labels and propagates.
fn reason_of(error: Error) -> Result<String> {
    match error {
        Error::Budget { .. } => Ok(format!(
            "the memory budget has no room for the orbital irreps ({error})"
        )),
        Error::Invalid(_) | Error::Unsupported(_) => {
            Ok(format!("the orbital irreps could not be read ({error})"))
        }
        other => Err(other),
    }
}

/// The irreps of the transitions of `operator`, or why there are none (the inner `Err`). Reading
/// the irreps is an addition to roots a calculation already computes, so a refusal of reading them
/// is a reason ([`reason_of`]) and the caller decides whether the request can go on without them;
/// an error that is not a property of the labels (an interruption, an allocation or kernel
/// failure) is the outer `Err`.
pub(super) fn partition<O: Operator>(
    integrals: &MolecularIntegrals,
    operator: &O,
) -> Result<std::result::Result<Partition, String>> {
    let frames = operator.frames();
    if frames.is_empty() {
        return Ok(Err(
            "this response has no real orbital frame to label (a spinor reference needs \
             the double group, which is not available)"
                .into(),
        ));
    }
    let orbitals: Vec<&DMatrix<f64>> = frames.iter().map(|f| f.orbitals).collect();
    let irreps = match OrbitalIrreps::of_frames(integrals, &orbitals) {
        Ok(Some(irreps)) => irreps,
        Ok(None) => {
            return Ok(Err(
                "a periodic supercell has no molecular point group".into()
            ))
        }
        Err(error) => return reason_of(error).map(Err),
    };
    if let Some(reason) = irreps.first().and_then(|i| i.reason.as_ref()) {
        return Ok(Err(format!(
            "the orbital irreps are unavailable ({reason})"
        )));
    }
    for (frame, irreps) in frames.iter().zip(&irreps) {
        let unsigned = irreps.orbital.iter().filter(|s| s.is_none()).count();
        if unsigned > 0 {
            return Ok(Err(format!(
                "{unsigned} of the {} canonical orbitals have no irrep signature: they are no \
                 eigenvectors of the generators of the subgroup (a degenerate multiplet in an \
                 arbitrary frame, or a molecule symmetric only to a tolerance)",
                frame.occupied + frame.empty
            )));
        }
    }
    let mut bits = Vec::with_capacity(operator.dimension());
    for (frame, irreps) in frames.iter().zip(&irreps) {
        for i in 0..frame.occupied {
            for a in 0..frame.empty {
                match irreps.product(i, frame.occupied + a) {
                    Some(b) => bits.push(b),
                    None => return Ok(Err("an orbital with a signature has no product".into())),
                }
            }
        }
    }
    if bits.len() != operator.dimension() {
        return Ok(Err(
            "the orbital frames of a response do not cover its transitions".into(),
        ));
    }
    let first = &irreps[0];
    Ok(Ok(Partition {
        subgroup: first.subgroup.clone(),
        names: first.irrep_names.clone(),
        bits,
    }))
}

/// The relative difference between `part` of the whole operator and the blocks' restricted
/// applications, on one probe vector with weight in every block: the whole operator is applied
/// once, each block's operator to its slice of the probe, and what the blocks do not reproduce
/// (the part of the output that leaves a block, or a restricted pass that differs from the whole
/// one) is measured against the whole output. One whole application, counted in the operator's
/// products.
fn leakage<O: Restrict>(
    operator: &O,
    restricted: &[O::On<'_>],
    groups: &[(usize, Vec<usize>)],
    part: Part,
) -> Result<f64> {
    let n = operator.dimension();
    let probe = DMatrix::from_fn(n, 1, |t, _| {
        2. * ((t as f64 + 1.) * 0.618_033_988_749_895).fract() - 1.
    });
    let mut difference = apply(operator, part, &probe)?;
    let total = difference.norm();
    for ((_, members), block) in groups.iter().zip(restricted) {
        let slice = DMatrix::from_fn(members.len(), 1, |r, _| probe[(members[r], 0)]);
        let out = apply(block, part, &slice)?;
        for (r, &t) in members.iter().enumerate() {
            difference[(t, 0)] -= out[(r, 0)];
        }
    }
    Ok(if total > 0. {
        difference.norm() / total
    } else {
        0.
    })
}

/// The operators of each irrep's block, restricted to its pairs, or the reason the operator
/// cannot be blocked (a term with no pair-restricted form, or blocks that do not reproduce the
/// whole operator: it couples the irreps). A failure that is not a reason (the budget, a kernel)
/// is an error.
fn prepare<'o, O: Restrict>(
    operator: &'o O,
    request: &Request,
    groups: &[(usize, Vec<usize>)],
) -> Result<std::result::Result<Vec<O::On<'o>>, String>> {
    let mut restricted = Vec::with_capacity(groups.len());
    for (_, members) in groups {
        match operator.restrict(members) {
            Ok(block) => restricted.push(block),
            Err(Error::Unsupported(reason)) => return Ok(Err(reason)),
            Err(other) => return Err(other),
        }
    }
    let parts: &[Part] = match request.approximation {
        super::Approximation::TammDancoff => &[Part::Resonant],
        super::Approximation::Casida => &[Part::Sum, Part::Difference],
    };
    for &part in parts {
        let leak = leakage(operator, &restricted, groups, part)?;
        if leak > BLOCK_LEAKAGE {
            return Ok(Err(format!(
                "the response operator couples the irreps: its blocks differ from the whole \
                 operator by {leak:.1e} of its norm (above {BLOCK_LEAKAGE:.0e})"
            )));
        }
    }
    Ok(Ok(restricted))
}

/// The lowest roots of `operator` for `request`, completed to whole multiplets, solved one irrep
/// at a time on the `restricted` operators of the `groups` of `partition` and merged by energy:
/// what [`super::roots`] returns.
///
/// The lowest `n` roots overall need not be the lowest `n` of each irrep, so a block holds as many
/// roots as the lowest transitions put there, and one more; a block is complete for a merged cut
/// when its highest root is not below the cut (or it holds every transition), and a block that is
/// not is solved again for twice the roots. The counters are those of every solve made. A
/// non-positive root of a block is the instability error of [`solve`], which names the irrep (a
/// root of a block is counted from the block's own lowest).
fn blocked_roots<O: Operator>(
    operator: &O,
    request: &Request,
    partition: &Partition,
    groups: &[(usize, Vec<usize>)],
    restricted: &[impl Operator],
) -> Result<(Solved, usize)> {
    let n = operator.dimension();
    check_count(n, request)?;
    let mut block_of = vec![0usize; n];
    for (b, (_, members)) in groups.iter().enumerate() {
        for &t in members {
            block_of[t] = b;
        }
    }
    let mut ascending: Vec<usize> = (0..n).collect();
    ascending.sort_by(|&a, &b| {
        operator.delta()[a]
            .total_cmp(&operator.delta()[b])
            .then(a.cmp(&b))
    });
    let mut held: Vec<Option<Solved>> = (0..restricted.len()).map(|_| None).collect();
    let (mut iterations, mut applications) = (0usize, 0usize);
    let mut extra = 3;
    loop {
        let target = (request.num_states + extra).min(n);
        let mut wanted = vec![0usize; restricted.len()];
        for &t in ascending.iter().take(target) {
            wanted[block_of[t]] += 1;
        }
        // One root more than the lowest transitions put in a block: the highest root of a block
        // must lie above the cut for the block to be complete.
        for (b, want) in wanted.iter_mut().enumerate() {
            *want = (*want + 1).min(groups[b].1.len());
        }
        let merged = loop {
            for (b, block) in restricted.iter().enumerate() {
                let have = held[b].as_ref().map_or(0, |s| s.values.len());
                if wanted[b] > have {
                    let name = &partition.names[groups[b].0];
                    let solved = solve(block, request, wanted[b]).map_err(|error| match error {
                        Error::Invalid(message) => invalid(format!(
                            "{message} (in the {name} block, whose roots are counted from its \
                             own lowest)"
                        )),
                        other => other,
                    })?;
                    iterations += solved.iterations;
                    applications += solved.applications;
                    held[b] = Some(solved);
                }
            }
            let mut all: Vec<(f64, usize, usize)> = Vec::new();
            for (b, solved) in held.iter().enumerate() {
                if let Some(solved) = solved {
                    all.extend(solved.values.iter().enumerate().map(|(c, &v)| (v, b, c)));
                }
            }
            all.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
            let cut = all[target - 1].0;
            let mut grew = false;
            for (b, group) in groups.iter().enumerate() {
                let Some(values) = held[b].as_ref().map(|s| &s.values) else {
                    continue;
                };
                let size = group.1.len();
                if values.len() < size && values.last().is_some_and(|&top| top < cut) {
                    wanted[b] = (2 * values.len()).min(size);
                    grew = true;
                }
            }
            if !grew {
                break all;
            }
        };
        let mut solved = Solved {
            values: Vec::with_capacity(target),
            plus: DMatrix::zeros(n, target),
            minus: DMatrix::zeros(n, target),
            residuals: Vec::with_capacity(target),
            iterations,
            applications,
            products: 0,
        };
        for (column, &(value, b, c)) in merged.iter().take(target).enumerate() {
            let roots = held[b]
                .as_ref()
                .ok_or_else(|| invalid("an irrep block has no roots"))?;
            for (row, &t) in groups[b].1.iter().enumerate() {
                solved.plus[(t, column)] = roots.plus[(row, c)];
                solved.minus[(t, column)] = roots.minus[(row, c)];
            }
            solved.values.push(value);
            solved.residuals.push(roots.residuals[c]);
        }
        let mut count = request.num_states;
        while count < target && solved.values[count] - solved.values[count - 1] < DEGENERATE_ROOTS {
            count += 1;
        }
        if count < target || target == n {
            return Ok((solved, count));
        }
        extra += 4;
    }
}

/// The record of a solve: the labels of the first `count` roots of `solved` over the irreps of
/// `partition`, and `not_blocked`, the reason the solve was not by irrep (`None` when it was).
fn record(
    partition: &Partition,
    solved: &Solved,
    count: usize,
    not_blocked: Option<String>,
) -> ExcitationSymmetry {
    let groups = partition.groups();
    let mut labels = Vec::with_capacity(count);
    let mut impurity = Vec::with_capacity(count);
    for root in 0..count {
        let weights: Vec<f64> = groups
            .iter()
            .map(|(_, members)| {
                members
                    .iter()
                    .map(|&t| solved.plus[(t, root)] * solved.minus[(t, root)])
                    .sum::<f64>()
                    .abs()
            })
            .collect();
        let total: f64 = weights.iter().sum();
        let best = weights
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .map_or(0, |(b, _)| b);
        let off = if total > 0. {
            (total - weights[best]) / total
        } else {
            1.
        };
        labels.push(if off <= IRREP_PURITY {
            partition.names[groups[best].0].clone()
        } else {
            MIXED.to_string()
        });
        impurity.push(off);
    }
    ExcitationSymmetry {
        subgroup: partition.subgroup.clone(),
        transitions: groups
            .iter()
            .map(|(bits, members)| (partition.names[*bits].clone(), members.len()))
            .collect(),
        labels,
        impurity,
        blocked: not_blocked.is_none(),
        reason: not_blocked,
    }
}

/// The roots of `operator` for `request` and their record, given the `plan` (the irreps of the
/// transitions, or why there are none).
///
/// With [`Blocking::Off`] the roots are [`super::roots`]'s. With [`Blocking::Auto`] the solve runs
/// by irrep when it can, and otherwise (no irreps, one irrep holding transitions, a term with no
/// pair-restricted form, an operator that couples the irreps) is [`super::roots`]'s with the
/// reason in the record. With [`Blocking::Required`] a solve that cannot run by irrep is refused
/// by name, never answered by the whole solve. A refusal to read the labels is a reason in the
/// record, not a failure of the request, unless blocking is required (an interruption or a kernel
/// fault is an error: [`partition`]). `Solved::products` is the operator's products over the
/// whole of it, the preparation of the blocks included.
pub(super) fn resolve<O: Restrict>(
    operator: &O,
    request: &Request,
    plan: std::result::Result<Partition, String>,
) -> Result<(Solved, usize, ExcitationSymmetry)> {
    let start = operator.products();
    let whole =
        |plan: Option<&Partition>, why: String| -> Result<(Solved, usize, ExcitationSymmetry)> {
            let (mut solved, count) = super::roots(operator, request)?;
            solved.products = operator.products() - start;
            let symmetry = match plan {
                Some(plan) => record(plan, &solved, count, Some(why)),
                None => ExcitationSymmetry::unavailable(why),
            };
            Ok((solved, count, symmetry))
        };
    let required = request.irrep_blocks == Blocking::Required;
    let decline =
        |plan: Option<&Partition>, why: String| -> Result<(Solved, usize, ExcitationSymmetry)> {
            if required {
                Err(Error::Unsupported(format!(
                    "irrep blocking was requested but {why}"
                )))
            } else {
                whole(plan, why)
            }
        };
    if request.irrep_blocks == Blocking::Off {
        return match &plan {
            Ok(plan) => whole(Some(plan), "irrep blocking is off for this request".into()),
            Err(reason) => whole(None, reason.clone()),
        };
    }
    let plan = match plan {
        Ok(plan) => plan,
        Err(reason) if required => {
            return decline(None, format!("the irreps are unavailable: {reason}"))
        }
        Err(reason) => return whole(None, reason),
    };
    let groups = plan.groups();
    if groups.len() < 2 {
        return decline(
            Some(&plan),
            "only one irrep holds transitions: there is nothing to block".into(),
        );
    }
    check_count(operator.dimension(), request)?;
    let restricted = match prepare(operator, request, &groups)? {
        Ok(restricted) => restricted,
        Err(reason) => return decline(Some(&plan), reason),
    };
    let (mut solved, count) = blocked_roots(operator, request, &plan, &groups, &restricted)?;
    solved.products = operator.products() - start;
    let symmetry = record(&plan, &solved, count, None);
    Ok((solved, count, symmetry))
}

/// The roots of `operator` for `request` and their record: the irreps of its transitions
/// ([`partition`]) and [`resolve`].
pub(super) fn roots_by_irrep<O: Restrict>(
    integrals: &MolecularIntegrals,
    operator: &O,
    request: &Request,
) -> Result<(Solved, usize, ExcitationSymmetry)> {
    resolve(operator, request, partition(integrals, operator)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::excitations::{Approximation, Spin};
    use mandacaru_math::linalg::real_eigen;

    /// A symmetric operator on 300 transitions in three irreps (transition `t` is in irrep
    /// `t % 3`), dense inside each irrep, with an optional coupling of the first two irreps.
    struct Synthetic {
        matrix: DMatrix<f64>,
        delta: Vec<f64>,
    }

    impl Synthetic {
        fn new(coupling: f64) -> Self {
            let n = 300;
            let matrix = DMatrix::from_fn(n, n, |i, j| {
                if i == j {
                    1. + 0.01 * i as f64
                } else if i % 3 == j % 3 {
                    0.02 * ((i * j) as f64).cos()
                } else if (i, j) == (0, 1) || (i, j) == (1, 0) {
                    coupling
                } else {
                    0.
                }
            });
            let delta = (0..n).map(|i| matrix[(i, i)]).collect();
            Self { matrix, delta }
        }
    }

    impl Operator for Synthetic {
        fn dimension(&self) -> usize {
            self.delta.len()
        }
        fn delta(&self) -> &[f64] {
            &self.delta
        }
        fn sum(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
            Ok(&self.matrix * block)
        }
        fn difference(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
            Ok(&self.matrix * block)
        }
        fn resonant(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
            Ok(&self.matrix * block)
        }
        fn spin(&self) -> Spin {
            Spin::Singlet
        }
    }

    /// The submatrix of a [`Synthetic`] operator over some transitions: the restriction a block
    /// takes, written the direct way (the rows and columns of the block).
    struct Submatrix {
        matrix: DMatrix<f64>,
        delta: Vec<f64>,
    }

    impl Operator for Submatrix {
        fn dimension(&self) -> usize {
            self.delta.len()
        }
        fn delta(&self) -> &[f64] {
            &self.delta
        }
        fn sum(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
            Ok(&self.matrix * block)
        }
        fn difference(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
            Ok(&self.matrix * block)
        }
        fn resonant(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
            Ok(&self.matrix * block)
        }
        fn spin(&self) -> Spin {
            Spin::Singlet
        }
    }

    impl Restrict for Synthetic {
        type On<'s>
            = Submatrix
        where
            Self: 's;
        fn restrict<'s>(&'s self, members: &[usize]) -> Result<Self::On<'s>> {
            Ok(Submatrix {
                matrix: DMatrix::from_fn(members.len(), members.len(), |r, c| {
                    self.matrix[(members[r], members[c])]
                }),
                delta: members.iter().map(|&t| self.delta[t]).collect(),
            })
        }
    }

    fn partition_of(operator: &Synthetic) -> Partition {
        Partition {
            subgroup: "C2v".into(),
            names: ["A1", "A2", "B1", "B2"].map(String::from).to_vec(),
            bits: (0..operator.dimension()).map(|t| t % 3).collect(),
        }
    }

    fn precise(wanted: usize, approximation: Approximation) -> Request {
        let mut request = Request::new(wanted);
        request.approximation = approximation;
        request.tolerance = 1e-10;
        request
    }

    #[test]
    fn the_merged_blocks_are_the_lowest_roots_of_the_whole_operator() {
        // Blocks of 100 transitions, asked for a handful of roots: each block runs the iterative
        // solver and holds a different number of the lowest roots. Both approximations (the paired
        // one with `B = 0`, whose roots are those of `A`).
        let operator = Synthetic::new(0.);
        let plan = partition_of(&operator);
        let (dense, _) = real_eigen(operator.matrix.clone()).unwrap();
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            for wanted in [1, 5, 9] {
                let request = precise(wanted, approximation);
                let groups = plan.groups();
                let restricted = prepare(&operator, &request, &groups)
                    .unwrap()
                    .expect("a block-diagonal operator is blocked");
                let (solved, count) =
                    blocked_roots(&operator, &request, &plan, &groups, &restricted).unwrap();
                assert!(count >= wanted && solved.values.len() >= count);
                for (k, (x, y)) in solved.values.iter().zip(&dense).enumerate() {
                    assert!(
                        (x - y).abs() < 1e-9,
                        "{approximation:?} n={wanted} root {k}: {x} against {y}"
                    );
                }
                let symmetry = record(&plan, &solved, count, None);
                assert!(symmetry.blocked && symmetry.impurity.iter().all(|&e| e < 1e-12));
                assert!(symmetry
                    .labels
                    .iter()
                    .all(|l| ["A1", "A2", "B1"].contains(&l.as_str())));
            }
        }
    }

    #[test]
    fn only_a_refusal_of_the_labels_is_a_reason_and_an_interruption_propagates() {
        for reason in [
            reason_of(Error::Budget {
                requested: 8,
                available: 4,
            }),
            reason_of(Error::Invalid("no group".into())),
            reason_of(Error::Unsupported("a spinor".into())),
        ] {
            let reason = reason.expect("a refusal of the labels is a reason");
            assert!(reason.contains("orbital irreps"), "{reason}");
        }
        assert!(matches!(
            reason_of(Error::Interrupted("the executor stopped".into())),
            Err(Error::Interrupted(message)) if message == "the executor stopped"
        ));
        assert!(matches!(
            reason_of(Error::Allocation),
            Err(Error::Allocation)
        ));
        assert!(matches!(
            reason_of(Error::Kernel("fault".into())),
            Err(Error::Kernel(_))
        ));
    }

    #[test]
    fn an_operator_that_couples_the_irreps_is_refused_by_name_when_blocking_is_required() {
        let operator = Synthetic::new(0.05);
        let mut request = Request::new(3);
        request.irrep_blocks = Blocking::Required;
        let Err(error) = resolve(&operator, &request, Ok(partition_of(&operator))) else {
            panic!("a coupled operator is not blocked when blocking is required");
        };
        assert!(matches!(error, Error::Unsupported(_)), "{error:?}");
        let message = error.to_string();
        assert!(
            message.contains("irrep blocking was requested")
                && message.contains("couples the irreps"),
            "{message}"
        );
    }

    #[test]
    fn a_coupled_operator_is_solved_whole_with_the_reason_unless_blocking_is_required() {
        let operator = Synthetic::new(0.05);
        let (dense, _) = real_eigen(operator.matrix.clone()).unwrap();
        for blocking in [Blocking::Auto, Blocking::Off] {
            let mut request = precise(3, Approximation::TammDancoff);
            request.irrep_blocks = blocking;
            let (solved, count, symmetry) =
                resolve(&operator, &request, Ok(partition_of(&operator)))
                    .expect("a request that does not require blocking is solved");
            assert!(!symmetry.blocked, "{blocking:?}");
            let reason = symmetry.reason.as_deref().expect("the reason is recorded");
            assert_eq!(
                reason.contains("couples the irreps"),
                blocking == Blocking::Auto,
                "{blocking:?}: {reason}"
            );
            for (k, x) in solved.values.iter().take(count).enumerate() {
                assert!((x - dense[k]).abs() < 1e-9, "{blocking:?} root {k}");
            }
        }
    }

    #[test]
    fn a_molecule_without_irreps_is_solved_whole_unless_blocking_is_required() {
        let operator = Synthetic::new(0.);
        let why = "3 of the 7 canonical orbitals have no irrep signature".to_string();
        let mut request = precise(2, Approximation::TammDancoff);
        for blocking in [Blocking::Auto, Blocking::Off] {
            request.irrep_blocks = blocking;
            let (_, _, symmetry) = resolve(&operator, &request, Err(why.clone())).unwrap();
            assert!(!symmetry.labeled() && !symmetry.blocked);
            assert_eq!(symmetry.reason.as_deref(), Some(why.as_str()));
        }
        request.irrep_blocks = Blocking::Required;
        let Err(error) = resolve(&operator, &request, Err(why.clone())) else {
            panic!("required blocking is refused without irreps");
        };
        let message = error.to_string();
        assert!(
            message.contains("irrep blocking was requested")
                && message.contains("no irrep signature"),
            "{message}"
        );
    }
}
