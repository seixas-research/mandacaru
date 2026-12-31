//! The foreign declarations of the MPI backend: the calls it makes and the Open MPI types and
//! constants they take. Nothing here is safe to call; `rank.rs` and `mod.rs` call each function
//! under the rules of "The MPI backend" in `crates/mandacaru-kernels/SAFETY.md` (Handles,
//! Initialization, Threads, Buffers, Status, Attributes, Errors).
//!
//! Open MPI's handles are pointers: a communicator, a datatype and an info object are addresses
//! of global objects the library exports (`ompi_mpi_comm_world`, `ompi_mpi_double`,
//! `ompi_mpi_info_null`). The binding is therefore tied to Open MPI.
//!
//! **Nothing numeric is trusted from memory.** The constants below the include and the layout of
//! the status object are measured by `build.rs`, which compiles and runs a C probe against the
//! `mpi.h` of the library being linked (see its documentation); the assertions at the end of this
//! file fail the build, by name, if the Rust declarations of the status object do not have the
//! measured size and offsets. The build also refused the library before this file was compiled
//! if its handles are not the exported objects assumed here.
#![allow(non_snake_case, non_upper_case_globals)]

use std::ffi::{c_char, c_int, c_void};

// `SUCCESS`, `THREAD_FUNNELED`, `COMM_TYPE_SHARED`, `ANY_TAG`, `TAG_UB_KEY` and the measured
// `STATUS_*` and `DOUBLE_SIZE` constants.
include!(concat!(env!("OUT_DIR"), "/mpi_abi.rs"));

/// An Open MPI communicator object; only its address is used.
#[repr(C)]
pub struct Communicator {
    _opaque: [u8; 0],
}

/// An Open MPI datatype object; only its address is used.
#[repr(C)]
pub struct Datatype {
    _opaque: [u8; 0],
}

/// An Open MPI info object; only its address is used.
#[repr(C)]
pub struct Info {
    _opaque: [u8; 0],
}

pub type Comm = *mut Communicator;

/// `MPI_Status` of Open MPI: the three public fields of the standard, then the two private ones
/// the library fills (the size must match so that the library never writes past a status). Only
/// `tag` is read by this crate; `source` and `error` are declared because the layout needs them
/// where they are, and the assertions below check the offsets of all three.
#[repr(C)]
#[derive(Default)]
pub struct Status {
    #[allow(dead_code)]
    source: c_int,
    pub tag: c_int,
    #[allow(dead_code)]
    error: c_int,
    // Written by the library, read by it in `MPI_Get_count`, never by this crate.
    #[allow(dead_code)]
    cancelled: c_int,
    #[allow(dead_code)]
    count: usize,
}

const _: () = {
    assert!(
        std::mem::size_of::<Status>() == STATUS_SIZE,
        "mandacaru-communications: the Rust MPI_Status declaration differs in size from the \
         MPI_Status of the linked Open MPI (ffi.rs against the build probe)"
    );
    assert!(
        std::mem::offset_of!(Status, source) == STATUS_SOURCE_OFFSET
            && std::mem::offset_of!(Status, tag) == STATUS_TAG_OFFSET
            && std::mem::offset_of!(Status, error) == STATUS_ERROR_OFFSET,
        "mandacaru-communications: the fields of the Rust MPI_Status declaration are not where the \
         linked Open MPI has MPI_SOURCE, MPI_TAG and MPI_ERROR (ffi.rs against the build probe)"
    );
    assert!(
        std::mem::size_of::<f64>() == DOUBLE_SIZE,
        "mandacaru-communications: the C double of the linked Open MPI is not an f64"
    );
    assert!(
        std::mem::size_of::<f32>() == FLOAT_SIZE,
        "mandacaru-communications: the C float of the linked Open MPI is not an f32"
    );
};

unsafe extern "C" {
    static ompi_mpi_comm_world: Communicator;
    static ompi_mpi_double: Datatype;
    static ompi_mpi_float: Datatype;
    static ompi_mpi_info_null: Info;

    pub fn MPI_Init_thread(
        argc: *mut c_int,
        argv: *mut *mut *mut c_char,
        required: c_int,
        provided: *mut c_int,
    ) -> c_int;
    pub fn MPI_Finalize() -> c_int;
    pub fn MPI_Abort(comm: Comm, code: c_int) -> c_int;
    pub fn MPI_Comm_rank(comm: Comm, rank: *mut c_int) -> c_int;
    pub fn MPI_Comm_size(comm: Comm, size: *mut c_int) -> c_int;
    pub fn MPI_Comm_get_attr(
        comm: Comm,
        keyval: c_int,
        value: *mut c_void,
        flag: *mut c_int,
    ) -> c_int;
    pub fn MPI_Comm_split(comm: Comm, color: c_int, key: c_int, newcomm: *mut Comm) -> c_int;
    pub fn MPI_Comm_split_type(
        comm: Comm,
        split_type: c_int,
        key: c_int,
        info: *mut Info,
        newcomm: *mut Comm,
    ) -> c_int;
    pub fn MPI_Comm_free(comm: *mut Comm) -> c_int;
    pub fn MPI_Bcast(
        buffer: *mut c_void,
        count: c_int,
        datatype: *mut Datatype,
        root: c_int,
        comm: Comm,
    ) -> c_int;
    pub fn MPI_Allgatherv(
        send: *const c_void,
        send_count: c_int,
        send_type: *mut Datatype,
        receive: *mut c_void,
        receive_counts: *const c_int,
        displacements: *const c_int,
        receive_type: *mut Datatype,
        comm: Comm,
    ) -> c_int;
    pub fn MPI_Send(
        buffer: *const c_void,
        count: c_int,
        datatype: *mut Datatype,
        destination: c_int,
        tag: c_int,
        comm: Comm,
    ) -> c_int;
    pub fn MPI_Recv(
        buffer: *mut c_void,
        count: c_int,
        datatype: *mut Datatype,
        source: c_int,
        tag: c_int,
        comm: Comm,
        status: *mut Status,
    ) -> c_int;
    pub fn MPI_Sendrecv(
        send: *const c_void,
        send_count: c_int,
        send_type: *mut Datatype,
        destination: c_int,
        send_tag: c_int,
        receive: *mut c_void,
        receive_count: c_int,
        receive_type: *mut Datatype,
        source: c_int,
        receive_tag: c_int,
        comm: Comm,
        status: *mut Status,
    ) -> c_int;
    pub fn MPI_Probe(source: c_int, tag: c_int, comm: Comm, status: *mut Status) -> c_int;
    pub fn MPI_Get_count(
        status: *const Status,
        datatype: *mut Datatype,
        count: *mut c_int,
    ) -> c_int;
}

/// `MPI_COMM_WORLD`: the address of an object the library exports (taken, never read).
pub fn world() -> Comm {
    (&raw const ompi_mpi_comm_world).cast_mut()
}

/// `MPI_DOUBLE`.
pub fn double() -> *mut Datatype {
    (&raw const ompi_mpi_double).cast_mut()
}

/// `MPI_FLOAT`.
pub fn float() -> *mut Datatype {
    (&raw const ompi_mpi_float).cast_mut()
}

/// The datatype of a message of the scalar `dtype`: `MPI_FLOAT` for float32, `MPI_DOUBLE` for
/// float64.
pub fn datatype(dtype: crate::Dtype) -> *mut Datatype {
    match dtype {
        crate::Dtype::F32 => float(),
        crate::Dtype::F64 => double(),
    }
}

/// `MPI_INFO_NULL`.
pub fn info_null() -> *mut Info {
    (&raw const ompi_mpi_info_null).cast_mut()
}
