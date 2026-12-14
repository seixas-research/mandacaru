//! What a rotation of a split state sends: nothing when its flip mask lies in the qubits a rank
//! holds whole, and one slice of amplitudes (16 bytes a row) to one partner rank when the mask
//! reaches the qubits that name the rank.
use crate::shared_state_support::{group, problem, FREE};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_quantum::shared::SharedProblem;

const M: usize = 4;
const QUBITS: usize = 2 * M;

#[test]
fn a_rotation_sends_a_slice_to_one_partner_only_when_its_mask_has_rank_bits() {
    for ranks in [2usize, 4] {
        let rank_bits = ranks.trailing_zeros() as usize;
        let low_qubits = QUBITS - rank_bits;
        let slice_bytes = 16 * (1u64 << low_qubits);
        let outcome = group(ranks)
            .run(|rank| {
                let built = problem(rank.context(), M, [2, 2], FREE);
                let is_low = |i: &usize| built.pool[*i].operator.terms[0].x >> low_qubits == 0;
                let low = (0..built.pool.len()).find(is_low).expect("a low generator");
                let high = (0..built.pool.len())
                    .find(|i| !is_low(i))
                    .expect("a high generator");
                let shared = SharedProblem::new(&built, Ranks::on(rank))?;
                let sent = |indices: &[usize], theta: &[f64]| {
                    let before = rank.traffic();
                    shared.prepare(indices, theta)?;
                    let after = rank.traffic();
                    Ok::<_, mandacaru_math::Error>((
                        after.bytes_sent - before.bytes_sent,
                        after.messages_sent - before.messages_sent,
                    ))
                };
                let none = sent(&[], &[])?;
                let one_low = sent(&[low], &[0.3])?;
                let one_high = sent(&[high], &[0.3])?;
                let two_high = sent(&[high, high], &[0.3, -0.1])?;
                Ok((none, one_low, one_high, two_high))
            })
            .unwrap();
        for (r, (none, low, high, two)) in outcome.iter().enumerate() {
            assert_eq!(
                low, none,
                "{ranks} ranks, rank {r}: a low mask sends nothing more"
            );
            assert_eq!(
                high.0 - none.0,
                slice_bytes,
                "{ranks} ranks, rank {r}: a high mask sends one slice"
            );
            assert_eq!(
                high.1 - none.1,
                1,
                "{ranks} ranks, rank {r}: to one partner"
            );
            assert_eq!(
                two.0 - none.0,
                2 * slice_bytes,
                "{ranks} ranks, rank {r}: one slice per rotation"
            );
        }
    }
}
