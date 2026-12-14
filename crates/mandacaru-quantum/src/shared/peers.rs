//! What the slices of a state say to each other, and the sums that cross them.
//!
//! [`RankPeers`] implements the algebra's [`Peers`] over a [`Ranks`] group: the exchange of two
//! slices, the hand-over of one slice to all, the sum of an integer. The sums of floating-point
//! numbers are the ordered ones below: each rank continues the accumulator of the rank before it,
//! adding its rows one at a time, so the additions are those of the one-process loop in the one
//! process's order, at any rank count. A per-rank partial sum added to the next would regroup
//! them and change the bits.
//!
//! The transport carries its numbers as `f64` slots (an outside interface: the wire format of the
//! rank group). A float32 number travels in a slot exactly and comes out of it exactly, and every
//! addition below is done in the type of the state, never in the slot's: the closure of a fold
//! reads the slots into `T`, adds in `T` and writes the result back.
use mandacaru_algebra::{slices::Peers, Scalar, OVERLAP_BLOCK};
use mandacaru_communications::Ranks;
use mandacaru_math::{Buffer, Error, Result};
use num_complex::Complex;

/// The message tag of the exchange of two slices.
const SWAP_TAG: u32 = 0x5356_5357;

/// The slices of one register on the ranks of a group, as the algebra's kernels talk to them: a
/// pairwise exchange of two slices, the hand-over of one slice to all, a sum of counts.
pub struct RankPeers<'a, 'r> {
    ranks: &'a Ranks<'r>,
}

impl<'a, 'r> RankPeers<'a, 'r> {
    pub fn new(ranks: &'a Ranks<'r>) -> Self {
        Self { ranks }
    }
}

/// The numbers of a slice as `re, im` pairs, each in the slot of the wire (a float32 number
/// survives it exactly).
fn pack<T: Scalar>(values: &[Complex<T>]) -> Vec<f64> {
    let mut out = Vec::with_capacity(2 * values.len());
    for value in values {
        out.push(value.re.report());
        out.push(value.im.report());
    }
    out
}

fn unpack<T: Scalar>(numbers: &[f64], out: &mut [Complex<T>]) -> Result<()> {
    if numbers.len() != 2 * out.len() {
        return Err(Error::Invalid(format!(
            "a slice of {} amplitudes arrived as {} numbers",
            out.len(),
            numbers.len()
        )));
    }
    for (value, pair) in out.iter_mut().zip(numbers.chunks_exact(2)) {
        *value = Complex::new(T::constant(pair[0]), T::constant(pair[1]));
    }
    Ok(())
}

impl<T: Scalar> Peers<T> for RankPeers<'_, '_> {
    fn swap(&mut self, offset: usize, own: &[Complex<T>], out: &mut [Complex<T>]) -> Result<()> {
        let partner = self.ranks.rank() ^ offset;
        // The packed copy, reserved before it is made; the exchange reserves the payload that
        // comes back and its reply holds it until the payload is unpacked.
        let _held = self.ranks.hold(2 * own.len())?;
        let packed = pack(own);
        let received = self
            .ranks
            .sendrecv(partner, partner, SWAP_TAG, &packed, 2 * out.len())?;
        drop(packed);
        unpack(received.payload(), out)
    }

    fn broadcast(
        &mut self,
        owner: usize,
        own: &[Complex<T>],
        out: &mut [Complex<T>],
    ) -> Result<()> {
        let _held = self.ranks.hold(2 * own.len())?;
        if self.ranks.rank() == owner {
            let mut packed = pack(own);
            return self.ranks.broadcast(owner, &mut packed);
        }
        let mut numbers = vec![0.; 2 * out.len()];
        self.ranks.broadcast(owner, &mut numbers)?;
        unpack(&numbers, out)
    }

    fn total(&mut self, local: usize) -> Result<usize> {
        let mut state = [0.];
        self.ranks.fold(&mut state, &mut |s| {
            s[0] += local as f64;
            Ok(())
        })?;
        Ok(state[0] as usize)
    }
}

/// A complex number held in two slots of a fold's state.
fn read<T: Scalar>(s: &[f64], at: usize) -> Complex<T> {
    Complex::new(T::constant(s[at]), T::constant(s[at + 1]))
}

fn write<T: Scalar>(s: &mut [f64], at: usize, value: Complex<T>) {
    (s[at], s[at + 1]) = (value.re.report(), value.im.report());
}

/// `sum conj(a_r) b_r` over the rows of the whole register, in row order.
pub(super) fn inner<T: Scalar>(
    ranks: &Ranks,
    a: &[Complex<T>],
    b: &[Complex<T>],
) -> Result<Complex<T>> {
    let mut state = [0.; 2];
    ranks.fold(&mut state, &mut |s| {
        let mut total = read::<T>(s, 0);
        for (x, y) in a.iter().zip(b) {
            total += x.conj() * *y;
        }
        write(s, 0, total);
        Ok(())
    })?;
    Ok(read(&state, 0))
}

/// `sqrt(sum |a_r|^2)` over the rows of the whole register, in row order.
pub(super) fn norm<T: Scalar>(ranks: &Ranks, a: &[Complex<T>]) -> Result<T> {
    let mut state = [0.];
    ranks.fold(&mut state, &mut |s| {
        let mut total = T::constant(s[0]);
        for x in a {
            total += x.norm_sqr();
        }
        s[0] = total.report();
        Ok(())
    })?;
    Ok(T::constant(state[0]).root())
}

/// The sum of the terms `produce` hands to `add(row, term)` (every rank on its own rows, in
/// ascending row order), added as a one-process overlap adds them: in row order from zero, or,
/// when `blocked`, in the fixed blocks of [`OVERLAP_BLOCK`] rows whose sums are then added in
/// block order. A block that spans two ranks is carried across the boundary open, so the
/// additions inside it follow the rows.
pub(super) fn overlap<T: Scalar>(
    ranks: &Ranks,
    blocked: bool,
    produce: impl Fn(&mut dyn FnMut(usize, Complex<T>)),
) -> Result<Complex<T>> {
    // total, open block, and the block the open sum belongs to (plus one; zero for none, an
    // integer in its slot).
    let mut state = [0.; 5];
    ranks.fold(&mut state, &mut |s| {
        let mut total = read::<T>(s, 0);
        let mut open = read::<T>(s, 2);
        let mut block = s[4] as usize;
        produce(&mut |row, term| {
            if !blocked {
                total += term;
                return;
            }
            let at = row / OVERLAP_BLOCK + 1;
            if at != block {
                total += open;
                open = Complex::default();
                block = at;
            }
            open += term;
        });
        write(s, 0, total);
        write(s, 2, open);
        s[4] = block as f64;
        Ok(())
    })?;
    let mut total = read::<T>(&state, 0);
    if blocked {
        total += read::<T>(&state, 2);
    }
    Ok(total)
}

/// `sum conj(hpsi_r) action_r` for each of the actions, every one in row order: one pass of the
/// accumulator for the lot.
pub(super) fn dots<T: Scalar>(
    ranks: &Ranks,
    hpsi: &[Complex<T>],
    actions: &[Buffer<Complex<T>>],
) -> Result<Vec<Complex<T>>> {
    let mut state = vec![0.; 2 * actions.len()];
    ranks.fold(&mut state, &mut |s| {
        for (g, action) in actions.iter().enumerate() {
            let mut total = read::<T>(s, 2 * g);
            for (h, a) in hpsi.iter().zip(action.as_slice()) {
                total += h.conj() * *a;
            }
            write(s, 2 * g, total);
        }
        Ok(())
    })?;
    Ok(state
        .chunks_exact(2)
        .map(|p| Complex::new(T::constant(p[0]), T::constant(p[1])))
        .collect())
}
