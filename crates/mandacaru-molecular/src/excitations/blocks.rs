//! The irreps of excitations, and the application of a response operator one irrep at a time.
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
//! * the **packed application** runs the same search on an operator that takes each trial vector
//!   apart by irrep ([`Packed`]): the orbital-pair passes run over each irrep's own pairs, and one
//!   whole-grid pass (the Hartree solve and the exchange-correlation kernel, both linear in the
//!   density) runs once. It needs the molecule's
//!   orbitals to have signatures and the grid passes not to couple the irreps, which it measures
//!   before the search ([`PACK_LEAKAGE`]).
//!
//! The operators that have a term with no pair-restricted form (a meta-GGA kernel, +U, the spin
//! polarization and the short-range exchange of a screened hybrid) are not packed.
//!
//! [`Blocking`] decides what a molecule that cannot be packed gets: `Auto` searches the whole
//! operator and says why in the record, `Off` never packs. The labels do not fail a request for
//! being unreadable: a memory budget with no room for them and a refusal of the geometry come
//! back as unlabeled roots, with the reason in the record. An interruption, an allocation failure
//! or a kernel fault is not a property of the labels and propagates ([`partition`]).
use super::packed::{leakage_limit, Group, Packed};
use super::restricted::Part;
use super::{check_count, Blocking, Operator, Request, Solved};
use crate::real::MolecularReal;
use crate::{irreps::OrbitalIrreps, MolecularIntegrals};
use mandacaru_math::{raised_tolerance, Error, Result};
use nalgebra::DMatrix;

/// The weight of a root's amplitudes outside its dominant irrep, relative to the whole, above
/// which the root has no label (`"mixed"`). The Davidson residual tolerance (default `1e-5`)
/// leaves an impurity amplitude of about the residual over the gap to the next root, a weight of
/// about `1e-9`, so a root that is pure in exact arithmetic passes with room; a root mixed across
/// irreps by a degenerate multiplet carries order one.
pub const IRREP_PURITY: f64 = 1e-6;

/// The label of a root whose amplitudes lie in more than one irrep.
pub const MIXED: &str = "mixed";

/// What an excitation request found out about the point group: the irreps of the roots, and
/// whether the operator was applied by irrep.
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
    /// whole. A root is labeled only when it is at most [`IRREP_PURITY`] (1e-6); the search of an
    /// operator applied by irrep clears the part of a correction vector outside its irrep once it
    /// is below [`PACK_CLEAN`] (1e-8) of the vector's weight, so a blocked root's impurity is
    /// rounding noise, well under that gate, not an exact zero.
    pub impurity: Vec<f64>,
    /// Whether the operator was applied by irrep ([`Packed`]).
    pub blocked: bool,
    /// Why there are no labels, or why the operator was not applied by irrep.
    pub reason: Option<String>,
    /// The measured difference between the packed operator and the whole one, relative to the
    /// whole operator's output ([`PACK_LEAKAGE`] is the largest accepted); `None` when it was not
    /// measured (blocking off, no labels, one irrep, a term that cannot be packed). The summary
    /// line of the run log reports it.
    pub leakage: Option<f64>,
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
            leakage: None,
        }
    }

    /// Whether the roots carry irrep labels.
    pub fn labeled(&self) -> bool {
        !self.subgroup.is_empty()
    }

    /// The one line of the run log and the result view: the subgroup, the irreps that hold
    /// transitions with their counts, and how the operator was applied (by irrep with the
    /// measured leakage of the packed operator, or whole with the reason).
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
            (true, _) => match self.leakage {
                Some(leakage) => format!("applied by irrep (leakage {leakage:.1e})"),
                None => "applied by irrep".to_string(),
            },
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
pub(crate) struct Frame<'a, R: MolecularReal = f64> {
    pub(crate) orbitals: &'a DMatrix<R>,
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
pub(super) fn partition<R: MolecularReal, O: Operator<R>>(
    integrals: &MolecularIntegrals<R>,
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
    let orbitals: Vec<&DMatrix<R>> = frames.iter().map(|f| f.orbitals).collect();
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

/// Turns every cluster of degenerate roots among the first `count` of `solved` into the irreps of
/// `partition`: inside a cluster any orthogonal combination is a root, and an eigensolver returns
/// an arbitrary one (a pi pair of a linear molecule comes out as two mixtures of the `B1` and
/// `B2` roots). The rotation diagonalizes the irrep-weighted sum of the cluster's weights
/// `sum_t plus[t, r] minus[t, s]` over the transitions of each irrep, and is orthogonal on the
/// amplitudes, so the roots and their normalization are unchanged. A cluster that reaches past
/// `count` is left alone.
fn separate_degenerate_roots<R: MolecularReal>(
    partition: &Partition,
    solved: &mut Solved<R>,
    count: usize,
) -> Result<()> {
    let groups = partition.groups();
    let tolerance = raised_tolerance::<R>(1e-6, 256);
    let mut start = 0;
    while start < count {
        let mut end = start + 1;
        while end < solved.values.len()
            && (solved.values[end] - solved.values[start]).mag()
                <= tolerance * (R::ONE + solved.values[start].mag())
        {
            end += 1;
        }
        if end - start > 1 && end <= count {
            let k = end - start;
            let mut combined = DMatrix::<R>::zeros(k, k);
            for (index, (_, members)) in groups.iter().enumerate() {
                let weight = R::constant(1. + 2. * index as f64);
                for r in 0..k {
                    for s in 0..k {
                        let mut sum = R::ZERO;
                        for &t in members {
                            sum += solved.plus[(t, start + r)] * solved.minus[(t, start + s)]
                                + solved.plus[(t, start + s)] * solved.minus[(t, start + r)];
                        }
                        combined[(r, s)] += weight * sum * R::constant(0.5);
                    }
                }
            }
            let (_, vectors) = mandacaru_math::linalg::real_eigen(combined)?;
            let plus = solved.plus.columns(start, k) * &vectors;
            let minus = solved.minus.columns(start, k) * &vectors;
            solved.plus.columns_mut(start, k).copy_from(&plus);
            solved.minus.columns_mut(start, k).copy_from(&minus);
        }
        start = end;
    }
    Ok(())
}

/// The record of a solve: the labels of the first `count` roots of `solved` over the irreps of
/// `partition`, and `not_blocked`, the reason the solve was not by irrep (`None` when it was).
fn record<R: MolecularReal>(
    partition: &Partition,
    solved: &Solved<R>,
    count: usize,
    not_blocked: Option<String>,
) -> ExcitationSymmetry {
    let groups = partition.groups();
    let mut labels = Vec::with_capacity(count);
    let mut impurity = Vec::with_capacity(count);
    for root in 0..count {
        let weights: Vec<R> = groups
            .iter()
            .map(|(_, members)| {
                members
                    .iter()
                    .map(|&t| solved.plus[(t, root)] * solved.minus[(t, root)])
                    .sum::<R>()
                    .mag()
            })
            .collect();
        let total: R = weights.iter().copied().sum();
        let best = weights
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_order(*b.1).then(b.0.cmp(&a.0)))
            .map_or(0, |(b, _)| b);
        let off = if total > R::ZERO {
            (total - weights[best]) / total
        } else {
            R::ONE
        };
        labels.push(if off.report() <= IRREP_PURITY {
            partition.names[groups[best].0].clone()
        } else {
            MIXED.to_string()
        });
        impurity.push(off.report());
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
        leakage: None,
    }
}

/// The roots of `operator` for `request` and their record, given the `plan` (the irreps of the
/// transitions, or why there are none).
///
/// With [`Blocking::Off`] the roots are [`super::roots`]'s. With [`Blocking::Auto`] the search runs
/// on the operator applied by irrep ([`Packed`]) when it can, and otherwise (no irreps, one irrep
/// holding transitions, a term with no pair-restricted form, an operator that couples the irreps)
/// is [`super::roots`]'s on the whole operator with the reason in the record. A refusal to read
/// the labels is a reason in the record, not a failure of the request (an interruption or a
/// kernel fault is an error: [`partition`]). `Solved::products` and `Solved::work` are the
/// operator's over the whole of it, the probes that measure the coupling included.
pub(super) fn resolve<R: MolecularReal, O: Group<R>>(
    operator: &O,
    request: &Request,
    plan: std::result::Result<Partition, String>,
) -> Result<(Solved<R>, usize, ExcitationSymmetry)> {
    let start = operator.products();
    let work_start = operator.work();
    let whole =
        |plan: Option<&Partition>, why: String| -> Result<(Solved<R>, usize, ExcitationSymmetry)> {
            let (mut solved, count) = super::roots(operator, request)?;
            solved.products = operator.products() - start;
            solved.work = operator.work().since(work_start);
            operator.release();
            if let Some(plan) = plan {
                separate_degenerate_roots(plan, &mut solved, count)?;
            }
            let symmetry = match plan {
                Some(plan) => record(plan, &solved, count, Some(why)),
                None => ExcitationSymmetry::unavailable(why),
            };
            Ok((solved, count, symmetry))
        };
    if request.irrep_blocks == Blocking::Off {
        return match &plan {
            Ok(plan) => whole(Some(plan), "irrep blocking is off for this request".into()),
            Err(reason) => whole(None, reason.clone()),
        };
    }
    let plan = match plan {
        Ok(plan) => plan,
        Err(reason) => return whole(None, reason),
    };
    let groups = plan.groups();
    if groups.len() < 2 {
        return whole(
            Some(&plan),
            "only one irrep holds transitions: there is nothing to block".into(),
        );
    }
    check_count(operator.dimension(), request)?;
    let packed = match Packed::new(operator, &groups)? {
        Ok(packed) => packed,
        Err(reason) => return whole(Some(&plan), reason),
    };
    let parts: &[Part] = match request.approximation {
        super::Approximation::TammDancoff => &[Part::Resonant],
        super::Approximation::Casida => &[Part::Sum, Part::Difference],
    };
    let leak = packed.leakage(parts)?;
    let limit = leakage_limit::<R>();
    if leak > limit {
        return whole(
            Some(&plan),
            format!(
                "the response operator couples the irreps: its applications by irrep differ from \
                 the whole operator's by {leak:.1e} of its norm (above {limit:.0e})"
            ),
        );
    }
    let (mut solved, count) = super::roots(&packed, request)?;
    solved.products = operator.products() - start;
    solved.work = operator.work().since(work_start);
    operator.release();
    separate_degenerate_roots(&plan, &mut solved, count)?;
    let mut symmetry = record(&plan, &solved, count, None);
    symmetry.leakage = Some(leak.report());
    Ok((solved, count, symmetry))
}

/// The roots of `operator` for `request` and their record: the irreps of its transitions
/// ([`partition`]) and [`resolve`].
pub(super) fn roots_by_irrep<R: MolecularReal, O: Group<R>>(
    integrals: &MolecularIntegrals<R>,
    operator: &O,
    request: &Request,
) -> Result<(Solved<R>, usize, ExcitationSymmetry)> {
    resolve(operator, request, partition(integrals, operator)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::excitations::packed::View;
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

    /// The kernel of a [`Synthetic`] operator over some transitions (its submatrix without the
    /// gaps on the diagonal), written the direct way (the rows and columns of the irrep).
    struct Submatrix {
        kernel: DMatrix<f64>,
    }

    impl View for Submatrix {
        fn symmetric(&self, y: &[f64]) -> Vec<f64> {
            (&self.kernel * DMatrix::from_column_slice(y.len(), 1, y))
                .iter()
                .copied()
                .collect()
        }
        fn antisymmetric(&self, y: &[f64]) -> Vec<f64> {
            self.symmetric(y)
        }
        fn put_density(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
            Ok(())
        }
        fn take_elements(&self, _: &[f64]) -> Result<Vec<f64>> {
            Ok(Vec::new())
        }
    }

    impl Group for Synthetic {
        type View<'s>
            = Submatrix
        where
            Self: 's;
        fn view<'s>(&'s self, members: &[usize]) -> Result<Self::View<'s>> {
            Ok(Submatrix {
                kernel: DMatrix::from_fn(members.len(), members.len(), |r, c| {
                    if r == c {
                        0.
                    } else {
                        self.matrix[(members[r], members[c])]
                    }
                }),
            })
        }
        fn grid(&self) -> Option<crate::excitations::packed::GridUse<'_>> {
            None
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
    fn the_packed_search_finds_the_lowest_roots_of_the_whole_operator() {
        // Three irreps of 100 transitions, asked for a handful of roots: the search runs on the
        // packed operator and finds the roots of the whole one, in both approximations (the paired
        // one with `B = 0`, whose roots are those of `A`), with pure labels and the measured
        // leakage of a block-diagonal operator.
        let operator = Synthetic::new(0.);
        let (dense, _) = real_eigen(operator.matrix.clone()).unwrap();
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            for wanted in [1, 5, 9] {
                let request = precise(wanted, approximation);
                assert_eq!(request.irrep_blocks, Blocking::Auto);
                let (solved, count, symmetry) =
                    resolve(&operator, &request, Ok(partition_of(&operator))).unwrap();
                assert!(count >= wanted && solved.values.len() >= count);
                for (k, (x, y)) in solved.values.iter().zip(&dense).enumerate() {
                    assert!(
                        (x - y).abs() < 1e-9,
                        "{approximation:?} n={wanted} root {k}: {x} against {y}"
                    );
                }
                assert!(symmetry.blocked && symmetry.impurity.iter().all(|&e| e < 1e-6));
                assert!(symmetry.leakage.is_some_and(|e| e < 1e-14), "{symmetry:?}");
                assert!(symmetry
                    .labels
                    .iter()
                    .all(|l| ["A1", "A2", "B1"].contains(&l.as_str())));
            }
        }
    }

    #[test]
    fn a_vector_noise_outside_its_irrep_is_cleared_and_a_mixture_is_kept() {
        let operator = Synthetic::new(0.);
        let plan = partition_of(&operator);
        let groups = plan.groups();
        let packed = Packed::new(&operator, &groups).unwrap().expect("packs");
        let mut noisy = nalgebra::DVector::from_fn(300, |t, _| if t % 3 == 1 { 1. } else { 1e-6 });
        packed.clean(&mut noisy);
        assert!((0..300).all(|t| (t % 3 == 1) == (noisy[t] != 0.)));
        let mut mixed = nalgebra::DVector::from_fn(300, |t, _| if t % 3 == 1 { 1. } else { 0.5 });
        packed.clean(&mut mixed);
        assert!((0..300).all(|t| mixed[t] != 0.));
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
    fn a_coupled_operator_is_solved_whole_with_the_reason() {
        let operator = Synthetic::new(0.05);
        let (dense, _) = real_eigen(operator.matrix.clone()).unwrap();
        for blocking in [Blocking::Auto, Blocking::Off] {
            let mut request = precise(3, Approximation::TammDancoff);
            request.irrep_blocks = blocking;
            let (solved, count, symmetry) =
                resolve(&operator, &request, Ok(partition_of(&operator)))
                    .expect("an operator that cannot be blocked is solved whole");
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
    fn a_molecule_without_irreps_is_solved_whole() {
        let operator = Synthetic::new(0.);
        let why = "3 of the 7 canonical orbitals have no irrep signature".to_string();
        let mut request = precise(2, Approximation::TammDancoff);
        for blocking in [Blocking::Auto, Blocking::Off] {
            request.irrep_blocks = blocking;
            let (_, _, symmetry) = resolve(&operator, &request, Err(why.clone())).unwrap();
            assert!(!symmetry.labeled() && !symmetry.blocked);
            assert_eq!(symmetry.reason.as_deref(), Some(why.as_str()));
        }
    }

    #[test]
    fn the_summary_reports_the_measured_leakage_of_a_blocked_operator() {
        let operator = Synthetic::new(0.);
        let request = precise(3, Approximation::TammDancoff);
        let (_, _, symmetry) = resolve(&operator, &request, Ok(partition_of(&operator))).unwrap();
        let summary = symmetry.summary();
        assert!(
            summary.contains("applied by irrep (leakage ") && symmetry.leakage.is_some(),
            "{summary}"
        );
    }
}
