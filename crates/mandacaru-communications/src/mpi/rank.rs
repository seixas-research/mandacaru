//! One rank of an MPI group and the [`Transport`] it offers.
//!
//! Every call of the library below is made under the rules of "The MPI backend" in
//! `crates/mandacaru-kernels/SAFETY.md`, and each `SAFETY` comment names the rules it rests on
//! (Handles, Initialization, Threads, Buffers, Status, Attributes, Errors): a buffer is a live
//! slice of exactly the counted length for the whole (blocking) call, a count fits a C `int`, a
//! status is a live object of the layout the build measured, and a handle is used by the one
//! thread that initialized the library.

use super::ffi;
use crate::in_process::rank_memory;
use crate::transport::{payload_bytes, Channel, Traffic, Transport};
use crate::wire::{Dtype, Payload, WireMut, WireRef};
use mandacaru_math::{Context, Error, Result};
use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::io::Write;
use std::marker::PhantomData;

/// How many distinct MPI tags a caller's `u32` tag is folded into: the standard guarantees tags
/// up to 32767 (`MPI_TAG_UB` is checked against it when the group starts), and the tags of the
/// callers are 32-bit constants. Tag 0 is the ordered fold.
const TAG_SPAN: u32 = 32_766;

/// The MPI tag of a channel. A caller's tag is folded modulo [`TAG_SPAN`] (plus one): two tags
/// that differ by a multiple of it are not told apart, which matters only for a receiver that
/// expects one and is sent the other, never for the delivery of a matching pair.
pub(crate) fn wire_tag(channel: Channel) -> c_int {
    match channel {
        Channel::Fold => 0,
        Channel::Tag(tag) => 1 + (tag % TAG_SPAN) as c_int,
    }
}

fn describe(tag: c_int) -> String {
    if tag == 0 {
        "the hand-over of an ordered fold".into()
    } else {
        format!("a point-to-point message of wire tag {tag}")
    }
}

/// A count of numbers as the C `int` every MPI call takes.
fn small(numbers: usize, what: &str) -> Result<c_int> {
    c_int::try_from(numbers).map_err(|_| {
        Error::Invalid(format!(
            "{what} of {numbers} numbers: an MPI count holds at most {}",
            c_int::MAX
        ))
    })
}

/// The address, the count and the MPI datatype of numbers to send.
fn outgoing(data: WireRef<'_>) -> (*const c_void, usize, *mut ffi::Datatype) {
    match data {
        WireRef::F32(values) => (values.as_ptr().cast(), values.len(), ffi::float()),
        WireRef::F64(values) => (values.as_ptr().cast(), values.len(), ffi::double()),
    }
}

/// The address, the count and the MPI datatype of numbers to receive into.
fn incoming(data: &mut WireMut<'_>) -> (*mut c_void, usize, *mut ffi::Datatype) {
    match data {
        WireMut::F32(values) => (values.as_mut_ptr().cast(), values.len(), ffi::float()),
        WireMut::F64(values) => (values.as_mut_ptr().cast(), values.len(), ffi::double()),
    }
}

/// `len` zeros of the scalar `dtype`, to be received into.
fn zeros(dtype: Dtype, len: usize) -> Payload {
    match dtype {
        Dtype::F32 => Payload::F32(vec![0.0; len]),
        Dtype::F64 => Payload::F64(vec![0.0; len]),
    }
}

/// The scalar of a message as the number the length exchange carries it as.
fn dtype_code(dtype: Dtype) -> f64 {
    match dtype {
        Dtype::F32 => 32.,
        Dtype::F64 => 64.,
    }
}

/// A length that travelled as a number.
fn whole_number(value: f64) -> Result<usize> {
    if value.is_finite() && value >= 0. && value.fract() == 0. && value <= f64::from(c_int::MAX) {
        Ok(value as usize)
    } else {
        Err(Error::Invalid(format!("{value} is not a message length")))
    }
}

/// Ends every process of the group with an error: the library is asked to abort the job, which
/// the launcher reports with a nonzero status. A peer waiting for the caller is never left
/// waiting for a message that cannot come. The message is written with a write whose failure is
/// ignored (a closed or broken standard error must not turn the abort into a panic).
pub(super) fn abort_group(comm: ffi::Comm, rank: Option<usize>, why: &str) -> ! {
    let line = match rank {
        Some(rank) => format!("mandacaru: MPI rank {rank}: {why}; aborting the group"),
        None => format!("mandacaru: MPI: {why}; aborting the group"),
    };
    let _ = writeln!(std::io::stderr(), "{line}");
    // SAFETY (SAFETY.md, MPI backend: Initialization, Handles, Errors): the library is
    // initialized (a rank exists only after `MPI_Init_thread`) and `comm` is the world
    // communicator; the call ends every process of the job and does not return.
    unsafe { ffi::MPI_Abort(comm, 1) };
    std::process::exit(1)
}

/// This process's rank of the world communicator, with its own budget and pool. A handle is used
/// by the one thread that created it (the library is initialized at the funneled thread level;
/// the lanes of a rank never call it), which the marker and the counters enforce: it is neither
/// `Send` nor `Sync`.
pub struct MpiRank {
    comm: ffi::Comm,
    rank: usize,
    size: usize,
    context: Context,
    traffic: Cell<Traffic>,
    _funneled: PhantomData<*const ()>,
}

impl MpiRank {
    /// Initializes the library, once for this process, and takes this process's place in the
    /// world: its rank, the size, and the budget of its node divided by the ranks on the node.
    /// A failure after the library is up aborts the group (no peer can be left waiting).
    pub(super) fn start(node_memory_bytes: usize, threads: Option<usize>) -> Result<Self> {
        let mut provided: c_int = -1;
        // SAFETY (SAFETY.md, MPI backend: Initialization, Buffers): both argument pointers may be
        // null (the library takes no command line from here) and `provided` is a live `int`;
        // called once per process (`Mpi::run` guards it).
        let code = unsafe {
            ffi::MPI_Init_thread(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                ffi::THREAD_FUNNELED,
                &mut provided,
            )
        };
        if code != ffi::SUCCESS {
            return Err(Error::Kernel(format!(
                "MPI_Init_thread failed with code {code}"
            )));
        }
        let comm = ffi::world();
        let abort = |why: String| -> ! { abort_group(comm, None, &why) };
        if provided < ffi::THREAD_FUNNELED {
            abort(format!(
                "the library provides thread level {provided}; the funneled level ({}) is needed",
                ffi::THREAD_FUNNELED
            ));
        }
        let bound = Self::tag_upper_bound(comm).unwrap_or_else(|why| abort(why));
        if bound <= TAG_SPAN as c_int {
            abort(format!(
                "the library's largest tag is {bound}; the tags of this backend need {}",
                TAG_SPAN + 1
            ));
        }
        let (rank, size) = (
            Self::query(comm, ffi::MPI_Comm_rank).unwrap_or_else(|why| abort(why)),
            Self::query(comm, ffi::MPI_Comm_size).unwrap_or_else(|why| abort(why)),
        );
        let on_node = Self::ranks_on_node(comm, rank).unwrap_or_else(|why| abort(why));
        // The ranks of a node share its hardware threads: the automatic worker count of each is
        // its share of them (a count asked for, or set in the environment, is kept as given).
        mandacaru_math::share_node_threads(on_node);
        let context = rank_memory(node_memory_bytes, on_node)
            .and_then(|share| Context::new(threads, share))
            .unwrap_or_else(|error| abort(format!("rank {rank} has no budget: {error}")));
        Ok(Self {
            comm,
            rank,
            size,
            context,
            traffic: Cell::new(Traffic::default()),
            _funneled: PhantomData,
        })
    }

    fn query(
        comm: ffi::Comm,
        call: unsafe extern "C" fn(ffi::Comm, *mut c_int) -> c_int,
    ) -> std::result::Result<usize, String> {
        let mut value: c_int = -1;
        // SAFETY (SAFETY.md, MPI backend: Handles, Buffers): `comm` is a live communicator and
        // `value` a live `int`.
        let code = unsafe { call(comm, &mut value) };
        match usize::try_from(value) {
            Ok(value) if code == ffi::SUCCESS => Ok(value),
            _ => Err(format!("a communicator query failed with code {code}")),
        }
    }

    /// The library's largest tag (`MPI_TAG_UB` of the world communicator).
    fn tag_upper_bound(comm: ffi::Comm) -> std::result::Result<c_int, String> {
        let mut attribute: *mut c_int = std::ptr::null_mut();
        let mut found: c_int = 0;
        // SAFETY (SAFETY.md, MPI backend: Attributes, Handles): `comm` is a live communicator and
        // the library stores, into the pointer-sized slot `attribute` it is given the address
        // of, the address of an `int` it owns; `found` is a live `int`.
        let code = unsafe {
            ffi::MPI_Comm_get_attr(
                comm,
                ffi::TAG_UB_KEY,
                (&raw mut attribute).cast::<c_void>(),
                &mut found,
            )
        };
        if code != ffi::SUCCESS || found == 0 || attribute.is_null() {
            return Err(format!("the largest tag is not available (code {code})"));
        }
        // SAFETY (SAFETY.md, MPI backend: Attributes): the library reported the attribute set
        // (`found`) and the address is non-null; the `int` it points to lives as long as the
        // communicator, and nothing writes it.
        Ok(unsafe { *attribute })
    }

    /// The ranks of the world that share this rank's node (shared memory), never assumed.
    fn ranks_on_node(comm: ffi::Comm, rank: usize) -> std::result::Result<usize, String> {
        let mut node: ffi::Comm = std::ptr::null_mut();
        // SAFETY (SAFETY.md, MPI backend: Handles): `comm` is live, the key is the world rank
        // (it orders the ranks of a node, the order is not used), the info is the library's null
        // info and `node` is a live handle slot.
        let code = unsafe {
            ffi::MPI_Comm_split_type(
                comm,
                ffi::COMM_TYPE_SHARED,
                rank as c_int,
                ffi::info_null(),
                &mut node,
            )
        };
        if code != ffi::SUCCESS || node.is_null() {
            return Err(format!("splitting the node failed with code {code}"));
        }
        let size = Self::query(node, ffi::MPI_Comm_size);
        // SAFETY (SAFETY.md, MPI backend: Handles): `node` was created above, is freed once, and
        // is not used again.
        unsafe { ffi::MPI_Comm_free(&mut node) };
        size
    }

    /// The worker threads of this rank: the count it was started with, or its share of the
    /// node's hardware threads when it was started with the automatic count.
    pub fn threads_per_rank(&self) -> usize {
        self.context.layout().threads
    }

    /// Ends the library for this process, after the last call on this handle, on every rank (a
    /// rank that finishes while a peer still communicates leaves the peer waiting). Consumes the
    /// handle, so no call follows it; the library is not initialized again in this process.
    pub fn finish(self) -> Result<()> {
        // SAFETY (SAFETY.md, MPI backend: Initialization, Threads): called once per process,
        // after the last call on any handle of this rank; the pool of the rank never calls the
        // library.
        let code = unsafe { ffi::MPI_Finalize() };
        if code == ffi::SUCCESS {
            Ok(())
        } else {
            Err(Error::Kernel(format!(
                "MPI_Finalize failed with code {code}"
            )))
        }
    }

    /// Ends the whole group with `why` as its error: the message is written to standard error
    /// with this rank's number, `MPI_Abort` ends every process of the job, and the launcher
    /// reports a nonzero status. For an error that a peer may be waiting on; a failure every
    /// rank sees alike (a refusal before any communication) is returned instead.
    pub fn abort(&self, why: &str) -> ! {
        abort_group(self.comm, Some(self.rank), why)
    }

    /// The result of `work`, or, if it failed, the end of the group: an error inside an
    /// operation that peers may already be waiting in is never returned from this rank alone.
    fn guard<T>(&self, what: &str, work: impl FnOnce() -> Result<T>) -> T {
        match work() {
            Ok(value) => value,
            Err(error) => self.abort(&format!("{what} failed: {error}")),
        }
    }

    fn check(&self, call: &str, code: c_int) -> Result<()> {
        if code == ffi::SUCCESS {
            Ok(())
        } else {
            Err(Error::Kernel(format!(
                "{call} on rank {} returned code {code}",
                self.rank
            )))
        }
    }

    fn check_peer(&self, peer: usize, what: &str) -> Result<()> {
        if peer >= self.size {
            return Err(Error::Invalid(format!(
                "{what} rank {peer} of a group of {}",
                self.size
            )));
        }
        if peer == self.rank {
            return Err(Error::Invalid(format!(
                "rank {} cannot {what} itself",
                self.rank
            )));
        }
        Ok(())
    }

    fn sent(&self, numbers: usize, dtype: Dtype, messages: usize) {
        let mut traffic = self.traffic.get();
        traffic.bytes_sent += payload_bytes(numbers, dtype);
        traffic.messages_sent += messages as u64;
        self.traffic.set(traffic);
    }

    fn received(&self, numbers: usize, dtype: Dtype, messages: usize) {
        let mut traffic = self.traffic.get();
        traffic.bytes_received += payload_bytes(numbers, dtype);
        traffic.messages_received += messages as u64;
        self.traffic.set(traffic);
    }

    /// The number of numbers of the scalar `dtype` a completed receive delivered.
    fn delivered(&self, status: &ffi::Status, dtype: Dtype) -> Result<usize> {
        let mut count: c_int = -1;
        // SAFETY (SAFETY.md, MPI backend: Status, Buffers): `status` was filled by a completed
        // call of this rank; `count` is a live `int`.
        let code = unsafe { ffi::MPI_Get_count(status, ffi::datatype(dtype), &mut count) };
        self.check("MPI_Get_count", code)?;
        usize::try_from(count).map_err(|_| Error::Kernel("a message of undefined length".into()))
    }

    /// The message of a completed receive must be the one expected: the tag is checked.
    fn expect_tag(&self, from: usize, expected: c_int, status: &ffi::Status) -> Result<()> {
        if status.tag != expected {
            return Err(Error::Invalid(format!(
                "rank {} expected {} from rank {from} but received {}: the ranks called different \
                 operations",
                self.rank,
                describe(expected),
                describe(status.tag)
            )));
        }
        Ok(())
    }

    /// One `MPI_Sendrecv`: `send` to rank `to` and `receive.len()` numbers from rank `from`, both
    /// progressing together. The message must carry `tag` and hold exactly `receive.len()`
    /// numbers.
    fn paired(
        &self,
        to: usize,
        from: usize,
        tag: c_int,
        send: WireRef<'_>,
        receive: &mut WireMut<'_>,
    ) -> Result<()> {
        let (send_address, send_len, send_type) = outgoing(send);
        let (receive_address, receive_len, receive_type) = incoming(receive);
        let send_count = small(send_len, "a paired exchange")?;
        let receive_count = small(receive_len, "a paired exchange")?;
        let mut status = ffi::Status::default();
        // SAFETY (SAFETY.md, MPI backend: Buffers, Status, Handles): `send` and `receive` are
        // distinct live slices of `send_count` and `receive_count` numbers of the datatypes
        // given (each the scalar of its slice) for the whole blocking call; the peers are valid
        // ranks of the world; the receive tag is the wildcard, checked below; `status` is a
        // live status object.
        let code = unsafe {
            ffi::MPI_Sendrecv(
                send_address,
                send_count,
                send_type,
                to as c_int,
                tag,
                receive_address,
                receive_count,
                receive_type,
                from as c_int,
                ffi::ANY_TAG,
                self.comm,
                &mut status,
            )
        };
        self.check("MPI_Sendrecv", code)?;
        self.expect_tag(from, tag, &status)?;
        let delivered = self.delivered(&status, receive.dtype())?;
        if delivered != receive_len {
            return Err(Error::Invalid(format!(
                "rank {from} sent {delivered} numbers to rank {}; {receive_len} expected",
                self.rank
            )));
        }
        Ok(())
    }

    /// The length of every rank's `local`, by an `MPI_Allgatherv` of two numbers each: the length
    /// and the scalar of the numbers, so that ranks that call the operation with different
    /// scalars all raise, naming both.
    fn lengths(&self, local: usize, dtype: Dtype) -> Result<Vec<usize>> {
        let own = [local as f64, dtype_code(dtype)];
        let mut all = vec![0.0; 2 * self.size];
        let twos = vec![2 as c_int; self.size];
        let at: Vec<c_int> = (0..self.size as c_int).map(|r| 2 * r).collect();
        // SAFETY (SAFETY.md, MPI backend: Buffers, Handles): `own` holds the two numbers sent;
        // `all` has room for `2 size` numbers and `twos`/`at` are `size` counts and offsets that
        // place two numbers per rank inside it.
        let code = unsafe {
            ffi::MPI_Allgatherv(
                own.as_ptr().cast(),
                2,
                ffi::double(),
                all.as_mut_ptr().cast(),
                twos.as_ptr(),
                at.as_ptr(),
                ffi::double(),
                self.comm,
            )
        };
        self.check("MPI_Allgatherv", code)?;
        if let Some(rank) = (0..self.size).find(|&r| all[2 * r + 1] != own[1]) {
            return Err(Error::Invalid(format!(
                "rank {rank} gathers numbers of another scalar than rank {}'s {}: the ranks \
                 called an all-gather with different scalars",
                self.rank,
                dtype.name()
            )));
        }
        (0..self.size).map(|r| whole_number(all[2 * r])).collect()
    }

    fn broadcast_checked(&self, root: usize, mut data: WireMut<'_>) -> Result<()> {
        if root >= self.size {
            return Err(Error::Invalid(format!(
                "broadcast from rank {root} of a group of {}",
                self.size
            )));
        }
        if self.size == 1 {
            return Ok(());
        }
        let dtype = data.dtype();
        let (address, len, datatype) = incoming(&mut data);
        let count = small(len, "a broadcast")?;
        // SAFETY (SAFETY.md, MPI backend: Buffers, Handles): `data` is a live slice of `count`
        // numbers of the datatype given (the scalar of the slice) for the whole call; `root` is a
        // valid rank; every rank passes the same root, count and scalar (the caller's contract).
        let code = unsafe { ffi::MPI_Bcast(address, count, datatype, root as c_int, self.comm) };
        self.check("MPI_Bcast", code)?;
        if self.rank == root {
            self.sent(len * (self.size - 1), dtype, self.size - 1);
        } else {
            self.received(len, dtype, 1);
        }
        Ok(())
    }

    fn all_gather_checked(&self, local: WireRef<'_>) -> Result<Vec<Payload>> {
        if self.size == 1 {
            return Ok(vec![local.to_payload()]);
        }
        let dtype = local.dtype();
        small(local.len(), "an all-gather")?;
        let lengths = self.lengths(local.len(), dtype)?;
        let total = lengths
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n))
            .ok_or(Error::Overflow)?;
        small(total, "an all-gather")?;
        // The in-process backend holds each message from the budget while it is copied (a
        // rank's own send and each payload it takes), one at a time, so a rank refuses an
        // all-gather exactly when its largest message does not fit. The same room is asked here,
        // so the refusal threshold is the backend's, not the transport's. The staging buffer of
        // the gather (the sum of the parts, once) is the caller's to reserve with the gathered
        // result, as `sum_units` and `gather_units` do.
        let largest = lengths.iter().copied().max().unwrap_or(0);
        drop(
            self.context
                .reserve(payload_bytes(largest, dtype) as usize)?,
        );
        let counts: Vec<c_int> = lengths.iter().map(|&n| n as c_int).collect();
        let offsets: Vec<c_int> = lengths
            .iter()
            .scan(0usize, |at, &n| {
                let here = *at;
                *at += n;
                Some(here as c_int)
            })
            .collect();
        let mut flat = zeros(dtype, total);
        let (send_address, send_len, datatype) = outgoing(local);
        let mut gathered = match &mut flat {
            Payload::F32(values) => WireMut::F32(values),
            Payload::F64(values) => WireMut::F64(values),
        };
        let (receive_address, _, _) = incoming(&mut gathered);
        // SAFETY (SAFETY.md, MPI backend: Buffers, Handles): `local` is a live slice of the
        // counted length; `flat` has room for `total` numbers of the same datatype, `counts` and
        // `offsets` are `size` entries that tile it exactly (every count is at most `total`,
        // which fits an `int`).
        let code = unsafe {
            ffi::MPI_Allgatherv(
                send_address,
                send_len as c_int,
                datatype,
                receive_address,
                counts.as_ptr(),
                offsets.as_ptr(),
                datatype,
                self.comm,
            )
        };
        self.check("MPI_Allgatherv", code)?;
        let peers = self.size - 1;
        self.sent(local.len() * peers, dtype, peers);
        self.received(total - local.len(), dtype, peers);
        let mut parts = Vec::with_capacity(self.size);
        let mut at = 0;
        for &n in &lengths {
            parts.push(match &flat {
                Payload::F32(values) => Payload::F32(values[at..at + n].to_vec()),
                Payload::F64(values) => Payload::F64(values[at..at + n].to_vec()),
            });
            at += n;
        }
        Ok(parts)
    }

    fn send_checked(&self, to: usize, channel: Channel, data: WireRef<'_>) -> Result<()> {
        self.check_peer(to, "send to")?;
        let (address, len, datatype) = outgoing(data);
        let count = small(len, "a message")?;
        // SAFETY (SAFETY.md, MPI backend: Buffers, Handles): `data` is a live slice of `count`
        // numbers of the datatype given (the scalar of the slice) for the whole blocking call,
        // which returns when the buffer may be reused; `to` is a valid rank other than this one.
        let code = unsafe {
            ffi::MPI_Send(
                address,
                count,
                datatype,
                to as c_int,
                wire_tag(channel),
                self.comm,
            )
        };
        self.check("MPI_Send", code)?;
        self.sent(len, data.dtype(), 1);
        Ok(())
    }

    fn receive_checked(&self, from: usize, channel: Channel, dtype: Dtype) -> Result<Payload> {
        self.check_peer(from, "receive from")?;
        let tag = wire_tag(channel);
        // The next message of `from` is looked at before it is taken: its tag says whether it is
        // the one expected, and its length says how much room it needs.
        let mut probed = ffi::Status::default();
        // SAFETY (SAFETY.md, MPI backend: Status, Handles): `probed` is a live status object;
        // `from` is a valid rank other than this one.
        let code = unsafe { ffi::MPI_Probe(from as c_int, ffi::ANY_TAG, self.comm, &mut probed) };
        self.check("MPI_Probe", code)?;
        self.expect_tag(from, tag, &probed)?;
        let numbers = self.delivered(&probed, dtype)?;
        let _held = self
            .context
            .reserve(payload_bytes(numbers, dtype) as usize)?;
        let mut payload = zeros(dtype, numbers);
        let mut buffer = match &mut payload {
            Payload::F32(values) => WireMut::F32(values),
            Payload::F64(values) => WireMut::F64(values),
        };
        let (address, _, datatype) = incoming(&mut buffer);
        let mut taken = ffi::Status::default();
        // SAFETY (SAFETY.md, MPI backend: Buffers, Status, Handles): `payload` is a live slice of
        // exactly the `numbers` the probed message holds, of the datatype given (the scalar the
        // caller expects); the source and tag are those probed, so the call takes that very
        // message (messages between two ranks do not overtake each other); `taken` is a live
        // status object (the status is never null).
        let code = unsafe {
            ffi::MPI_Recv(
                address,
                numbers as c_int,
                datatype,
                from as c_int,
                tag,
                self.comm,
                &mut taken,
            )
        };
        self.check("MPI_Recv", code)?;
        self.received(numbers, dtype, 1);
        Ok(payload)
    }
}

impl Transport for MpiRank {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size
    }

    fn context(&self) -> &Context {
        &self.context
    }

    fn traffic(&self) -> Traffic {
        self.traffic.get()
    }

    fn broadcast_wire(&self, root: usize, data: WireMut<'_>) -> Result<()> {
        self.guard("a broadcast", || self.broadcast_checked(root, data));
        Ok(())
    }

    fn all_gather_wire(&self, local: WireRef<'_>) -> Result<Vec<Payload>> {
        Ok(self.guard("an all-gather", || self.all_gather_checked(local)))
    }

    /// `MPI_Send`: it returns when `data` may be reused, which for a large message is when the
    /// receiver has begun to take it. A caller therefore never sends to a rank that is not going
    /// to receive without sending first (the ordered fold hands its accumulator to a rank
    /// waiting for it).
    fn send_on(&self, to: usize, channel: Channel, data: WireRef<'_>) -> Result<()> {
        self.guard("a send", || self.send_checked(to, channel, data));
        Ok(())
    }

    fn receive_on(&self, from: usize, channel: Channel, dtype: Dtype) -> Result<Payload> {
        Ok(self.guard("a receive", || self.receive_checked(from, channel, dtype)))
    }

    /// The reply length is not known to this call, so the lengths are exchanged first by an
    /// `MPI_Sendrecv` of their own and then the numbers by another; the room for the reply is
    /// reserved from this rank's budget once the peer has declared its length, before anything is
    /// allocated for it. [`Transport::sendrecv_exact`], which the callers of
    /// [`crate::TransportExt::sendrecv_as`] reach and which knows the length, is a single
    /// `MPI_Sendrecv`.
    fn sendrecv_on(
        &self,
        to: usize,
        from: usize,
        channel: Channel,
        data: WireRef<'_>,
    ) -> Result<Payload> {
        Ok(self.guard("a paired exchange", || {
            self.check_peer(to, "send to")?;
            self.check_peer(from, "receive from")?;
            let tag = wire_tag(channel);
            let dtype = data.dtype();
            // The lengths are counts: they travel as float64, whatever the scalar of the numbers.
            let mut length = [0.0];
            self.paired(
                to,
                from,
                tag,
                WireRef::F64(&[data.len() as f64]),
                &mut WireMut::F64(&mut length),
            )?;
            let count = whole_number(length[0])?;
            let _held = self.context.reserve(payload_bytes(count, dtype) as usize)?;
            let mut payload = zeros(dtype, count);
            let mut buffer = match &mut payload {
                Payload::F32(values) => WireMut::F32(values),
                Payload::F64(values) => WireMut::F64(values),
            };
            self.paired(to, from, tag, data, &mut buffer)?;
            self.sent(data.len(), dtype, 1);
            self.received(count, dtype, 1);
            Ok(payload)
        }))
    }

    /// One `MPI_Sendrecv` of the numbers: the reply length is `incoming`, whose room the caller
    /// has reserved from this rank's budget before anything is sent.
    fn sendrecv_exact(
        &self,
        to: usize,
        from: usize,
        channel: Channel,
        data: WireRef<'_>,
        incoming: usize,
    ) -> Result<Payload> {
        Ok(self.guard("a paired exchange", || {
            self.check_peer(to, "send to")?;
            self.check_peer(from, "receive from")?;
            let dtype = data.dtype();
            let mut payload = zeros(dtype, incoming);
            let mut buffer = match &mut payload {
                Payload::F32(values) => WireMut::F32(values),
                Payload::F64(values) => WireMut::F64(values),
            };
            self.paired(to, from, wire_tag(channel), data, &mut buffer)?;
            self.sent(data.len(), dtype, 1);
            self.received(incoming, dtype, 1);
            Ok(payload)
        }))
    }
}
