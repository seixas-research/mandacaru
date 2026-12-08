//! Run-time library path of the optional MPI example.
//!
//! With the `mpi` feature, the transport crate's build script reports the directories the MPI
//! wrapper names for the run-time search path (`-Wl,-rpath`, on Linux); the example that is a
//! binary of this crate gets them, so a cluster run needs no `LD_LIBRARY_PATH`. Without the
//! feature, nothing happens.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_MPI").is_none() {
        return;
    }
    let Ok(directories) = std::env::var("DEP_MANDACARU_MPI_RPATH") else {
        return;
    };
    for directory in directories.split(':').filter(|d| !d.is_empty()) {
        println!("cargo:rustc-link-arg-examples=-Wl,-rpath,{directory}");
    }
}
