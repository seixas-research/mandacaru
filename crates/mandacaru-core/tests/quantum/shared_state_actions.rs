//! An operator acting on the slices of a state gives the rows of its one-process action, bit for
//! bit, by each of the three routes the one-process action takes: the gather (many strings, a
//! state with an eighth of its rows nonzero), the scatter of one flip mask, and the scatter of
//! several masks. A number-conserving ansatz state is never dense enough for the gather at any
//! size the solver reaches, so the kernels are driven here directly, on a state that is.
use crate::shared_state_support::{bits, group};
use mandacaru_algebra::{slices::Slice, Basis, Operator};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::{Context, C64};
use mandacaru_quantum::shared::RankPeers;

const QUBITS: usize = 8;
const ROWS: usize = 1 << QUBITS;

/// The Pauli label whose letters are the base-four digits of `k` (`I`, `X`, `Y`, `Z`).
fn label(k: usize) -> String {
    (0..QUBITS)
        .map(|q| ['I', 'X', 'Y', 'Z'][(k >> (2 * q)) & 3])
        .collect()
}

/// An operator of more than a thousand strings over many flip masks, and an identity string.
fn many_masks(ctx: &Context) -> Operator {
    let mut terms: Vec<(String, C64)> = vec![("I".repeat(QUBITS), C64::new(0.37, 0.))];
    terms.extend(
        (1..1 << (2 * QUBITS))
            .step_by(59)
            .map(|k| (label(k), C64::new(0.01 * (1 + k % 13) as f64, 0.))),
    );
    Operator::new(ctx, QUBITS, &terms).unwrap()
}

/// An operator of one flip mask (`X` on the first qubit, `I` or `Z` elsewhere).
fn one_mask(ctx: &Context) -> Operator {
    let terms: Vec<(String, C64)> = (0..1 << (QUBITS - 1))
        .map(|k| {
            let rest: String = (0..QUBITS - 1)
                .map(|q| if (k >> q) & 1 == 1 { 'Z' } else { 'I' })
                .collect();
            (format!("X{rest}"), C64::new(0.02 * (1 + k % 7) as f64, 0.))
        })
        .collect();
    Operator::new(ctx, QUBITS, &terms).unwrap()
}

/// A state with `nonzero` of its rows nonzero, spread over the register.
fn state(nonzero: usize) -> Vec<C64> {
    let stride = ROWS / nonzero;
    (0..ROWS)
        .map(|i| {
            if i % stride == 0 {
                C64::new((0.7 * i as f64 + 1.).sin(), (0.3 * i as f64).cos())
            } else {
                C64::default()
            }
        })
        .collect()
}

/// `operator` acting on `input` as the whole register, and as the slices of `ranks` ranks, with
/// the centered form when `centered`: the rows each gives, as bits.
fn actions(
    make: &(dyn Fn(&Context) -> Operator + Sync),
    input: &[C64],
    centered: bool,
    ranks: usize,
) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let operator = make(&ctx);
    let basis = Basis::register(&ctx, QUBITS).unwrap();
    let mut whole = vec![C64::default(); ROWS];
    if centered {
        operator.apply_centered_into(&basis, input, &mut whole);
    } else {
        operator.apply_into(&basis, input, &mut whole);
    }
    let parts = group(ranks)
        .run(|rank| {
            let operator = make(rank.context());
            let slice = Slice::new(QUBITS, rank.size(), rank.rank())?;
            let own = &input[slice.range()];
            let mut scratch = vec![C64::default(); slice.len()];
            let mut out = vec![C64::default(); slice.len()];
            let group = Ranks::on(rank);
            operator.apply_slice(
                centered,
                slice,
                own,
                &mut scratch,
                &mut RankPeers::new(&group),
                &mut out,
            )?;
            Ok(out)
        })
        .unwrap();
    (bits(&whole), bits(&parts.concat()))
}

#[test]
fn the_gather_route_gives_the_rows_of_the_single_process_action() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let terms = many_masks(&ctx).terms.len();
    let input = state(ROWS / 4);
    let nonzero = input.iter().filter(|a| **a != C64::default()).count();
    // The gate of the one-process action: the work, and an eighth of the rows nonzero.
    assert!(ROWS * (terms - 1) >= 1 << 18, "{terms} strings");
    assert!(nonzero * 8 >= ROWS, "{nonzero} nonzero rows");
    for centered in [false, true] {
        for ranks in [1usize, 2, 4, 8] {
            let (whole, parts) = actions(&many_masks, &input, centered, ranks);
            assert_eq!(whole, parts, "gather, centered {centered}, {ranks} ranks");
        }
    }
}

#[test]
fn the_scatter_of_one_flip_mask_gives_the_rows_of_the_single_process_action() {
    let input = state(5);
    for ranks in [1usize, 2, 4, 8] {
        let (whole, parts) = actions(&one_mask, &input, false, ranks);
        assert_eq!(whole, parts, "one mask, {ranks} ranks");
    }
}

#[test]
fn the_scatter_of_several_flip_masks_gives_the_rows_of_the_single_process_action() {
    let input = state(5);
    for centered in [false, true] {
        for ranks in [1usize, 2, 4, 8] {
            let (whole, parts) = actions(&many_masks, &input, centered, ranks);
            assert_eq!(
                whole, parts,
                "several masks, centered {centered}, {ranks} ranks"
            );
        }
    }
}
