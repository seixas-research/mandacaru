//! Link arguments of the extension module.
//!
//! With the `mpi` feature, the transport crate's build script reports the directories the MPI
//! wrapper names for the run-time search path; the extension gets them as `-Wl,-rpath`, so a
//! cluster run needs no `LD_LIBRARY_PATH`. Without the feature, nothing of MPI is linked.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    pyo3_build_config::add_extension_module_link_args();
    if std::env::var_os("CARGO_FEATURE_MPI").is_none() {
        return;
    }
    let Ok(directories) = std::env::var("DEP_MANDACARU_MPI_RPATH") else {
        return;
    };
    for directory in directories.split(':').filter(|d| !d.is_empty()) {
        println!("cargo:rustc-link-arg-cdylib=-Wl,-rpath,{directory}");
    }
}
