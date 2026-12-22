//! The bands a result has solved at a list of k-points, kept for the next call that asks for the
//! same list.
//!
//! A density of states, the projected one after it, and the same on the irreducible zone each ask
//! [`crate::analysis::bands_at`] for the bands of one list of points, and each used to form every
//! point's matrices and diagonalize it again. What the bands are depends on the result (its
//! potential, its exchange and its Hubbard operators), on the crystal and setup it was solved
//! with, and on the points, so the eigenvalues and the `|y|^2` projections of a list are the same
//! whenever that list comes again for the same pair: they are kept under the exact bits of the
//! list and the unique identity of the crystal and the setup of the call ([`Owner`]), and handed back as
//! the copy of what the first call returned. A result asked with another crystal or setup (not a
//! use the API has, but one it does not rule out) never reads what the first pair formed.
//!
//! What is kept is small (`spins * points * bands * (1 + bands)` numbers: 3 MB for 8 points of 208
//! bands) beside the matrices that formed it (the samples of every orbital on the grid, several
//! megabytes per point), which is why the bands are kept and the matrices are not. It is reserved
//! from the context before it is stored (as reclaimable memory, which the context counts as free)
//! and within a quarter of the memory that is free, the oldest list first out; the context takes it
//! all back ([`Reclaim`]) when any other reservation would not fit, and no region is sized or
//! refused for it, so keeping the bands never makes a call that fits without them fail, and the
//! call that asked for them forms them again, the same bits. The reservation is an ordinary one
//! (counted as used) until the store holds it; it is marked reclaimable under the store's lock, so
//! every byte the context counts as free is a byte [`Reclaim::reclaim`] gives back (it waits for
//! that lock, which nothing holds across a reservation).
use super::analysis::OffMeshBands;
use super::setup::PeriodicSetup;
use super::Crystal;
use mandacaru_math::{product, Context, Reclaim, Reservation, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// A number drawn once from a process-wide counter when a crystal or a setup is built, and never
/// again. The kept key uses it, not the object's address: a result does not own the crystal and
/// the setup it was solved with (the store lives in the `PeriodicResult`, which a caller may keep
/// after dropping them), and a new object built at a dropped one's address would otherwise read
/// the dropped one's bands. Nothing but `fresh` makes one, so two objects never share one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Identity(u64);

impl Identity {
    pub fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// The crystal and the setup a list was solved with: the pair `bands_at` was called with.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Owner {
    crystal: Identity,
    setup: Identity,
}

impl Owner {
    pub fn of<R: crate::real::PeriodicReal>(c: &Crystal<R>, setup: &PeriodicSetup) -> Self {
        Self {
            crystal: c.identity,
            setup: setup.identity,
        }
    }
}

/// The bands of the lists a result has been asked for, newest last.
#[derive(Default)]
pub struct KeptBands {
    held: Arc<Held>,
}

#[derive(Default)]
struct Held {
    slots: Mutex<Slots>,
}

#[derive(Default)]
struct Slots {
    entries: VecDeque<Entry>,
    bytes: usize,
}

struct Entry {
    owner: Owner,
    fractional: Vec<[f64; 3]>,
    bands: OffMeshBands,
    bytes: usize,
    /// What the entry holds of the context's budget.
    _hold: Reservation,
}

impl Entry {
    /// Whether this is the entry of `list` for `owner`: the same points to the last bit (a
    /// `-0.0` is another point's matrices), in the same order.
    fn is(&self, owner: Owner, list: &[[f64; 3]]) -> bool {
        self.owner == owner
            && self.fractional.len() == list.len()
            && self
                .fractional
                .iter()
                .zip(list)
                .all(|(p, q)| p.iter().zip(q).all(|(x, y)| x.to_bits() == y.to_bits()))
    }
}

impl Reclaim for Held {
    fn reclaim(&self) -> usize {
        // Waited for, not tried: nothing under this lock reserves from the context (a read copies
        // and a keep stores what it reserved before taking the lock), so no thread holds it while
        // asking for memory, and a reader on another thread lets go within a copy.
        let Ok(mut slots) = self.slots.lock() else {
            return 0;
        };
        let bytes = slots.bytes;
        slots.entries.clear();
        slots.bytes = 0;
        bytes
    }
}

impl KeptBands {
    /// A copy of the bands kept for exactly `fractional` and `owner`, if any.
    pub fn read(&self, owner: Owner, fractional: &[[f64; 3]]) -> Option<OffMeshBands> {
        let slots = self.held.slots.lock().ok()?;
        slots
            .entries
            .iter()
            .find(|entry| entry.is(owner, fractional))
            .map(|entry| entry.bands.clone())
    }

    /// Keeps `bands` as what `fractional` gives, within a quarter of the memory `ctx` has free
    /// (counting what this store holds), the oldest lists first out. A list that does not fit, or
    /// whose reservation the budget refuses, is not kept: the next call forms it again.
    pub fn keep(
        &self,
        ctx: &Context,
        owner: Owner,
        fractional: &[[f64; 3]],
        bands: &OffMeshBands,
    ) -> Result<()> {
        let bytes = product(&[bands.eigenvalues.len() + bands.projections.len(), 8])?
            .saturating_add(product(&[fractional.len(), 24])?);
        // What the store holds already counts as free (it is reclaimable), so a quarter of the
        // free memory is a quarter of the whole it may take, held bytes included.
        let allowed = ctx.free_budget_bytes() / 4;
        if bytes > allowed {
            return Ok(());
        }
        let as_holder: Arc<dyn Reclaim> = self.held.clone();
        ctx.enroll_reclaimable(&as_holder);
        // Reserved before it is stored, with no lock held (the reservation may ask this store to
        // give back, which takes the lock): a refusal, or the context taking the store back to
        // make room, is not an error here. It counts as used until it is in the store.
        let Ok(mut hold) = ctx.reserve(bytes) else {
            return Ok(());
        };
        let Ok(mut slots) = self.held.slots.lock() else {
            return Ok(());
        };
        if let Some(at) = slots
            .entries
            .iter()
            .position(|entry| entry.is(owner, fractional))
        {
            if let Some(old) = slots.entries.remove(at) {
                slots.bytes -= old.bytes;
            }
        }
        while slots.bytes + bytes > allowed {
            let Some(old) = slots.entries.pop_front() else {
                break;
            };
            slots.bytes -= old.bytes;
        }
        if slots.bytes + bytes > allowed {
            return Ok(());
        }
        // Marked under the lock that `reclaim` waits for, in the same step that stores it: from
        // the mark on, the context counts these bytes as free and can have them back.
        hold.make_reclaimable();
        slots.bytes += bytes;
        slots.entries.push_back(Entry {
            owner,
            fractional: fractional.to_vec(),
            bands: bands.clone(),
            bytes,
            _hold: hold,
        });
        Ok(())
    }
}
