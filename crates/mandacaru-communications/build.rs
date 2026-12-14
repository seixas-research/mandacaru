//! The optional MPI backend's build: the check of the library, its link flags.
//!
//! Without the `mpi` feature this script does nothing: the crate needs no system library and the
//! wheel never links one. With it, the compiler wrapper of the MPI installation (`mpicc`, or the
//! program named by `MANDACARU_MPICC` or `MPICC`) is asked three things.
//!
//! 1. **Is it the library the binding was written for?** A tiny C program is compiled with the
//!    wrapper against the library's own `mpi.h` and run. It prints the facts `src/mpi/ffi.rs`
//!    depends on: the Open MPI major version (refused outside 4 and 5, the versions the binding
//!    was checked against, so an unknown future major is refused by name rather than trusted),
//!    the values of the constants the binding passes (`MPI_SUCCESS`, `MPI_THREAD_FUNNELED`,
//!    `MPI_COMM_TYPE_SHARED`, `MPI_ANY_TAG`, the key of `MPI_TAG_UB`), the size and field offsets
//!    of `MPI_Status`, that the handles are pointers and are the addresses of the objects the
//!    library exports (`ompi_mpi_comm_world`, `ompi_mpi_double`, `ompi_mpi_info_null`). The
//!    program does not compile against MPICH, Intel MPI or any library derived from MPICH (their
//!    handles are integers and `mpi.h` has no `OMPI_MAJOR_VERSION`): the build stops by name.
//!    The numbers are written to `mpi_abi.rs`, which `ffi.rs` includes, and the Rust declaration
//!    of the status object is asserted against the measured layout at compile time: no constant
//!    of the binding is a copy from a header read once.
//! 2. **What does it link?** `--showme:link` names the libraries (`-L`, `-l`) and, on Linux,
//!    the run-time path (`-Wl,-rpath`), which is kept: it is applied to this crate's own targets
//!    and passed on as `DEP_MANDACARU_MPI_RPATH` to the build script of a dependent that links
//!    a binary (`mandacaru-core` does for its example), so a cluster needs no `LD_LIBRARY_PATH`.
//! 3. **Can it run here?** The probe is executed, so a cross build cannot check the library and
//!    is refused by name.
//!
//! A missing wrapper has a message of its own.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::Path;
use std::process::Command;

/// The Open MPI majors the binding was checked against (4.0 and 5.0).
const OLDEST_OPEN_MPI: i64 = 4;
const NEWEST_OPEN_MPI: i64 = 5;

/// The facts of the library, one `name=value` per line.
const PROBE: &str = r##"
#include <mpi.h>
#include <stddef.h>
#include <stdio.h>

#ifndef OMPI_MAJOR_VERSION
#error "mpi.h does not define OMPI_MAJOR_VERSION: this is not Open MPI"
#endif

int main(void) {
    MPI_Status status;
    printf("ompi_major=%d\n", (int)OMPI_MAJOR_VERSION);
    printf("success=%d\n", (int)MPI_SUCCESS);
    printf("thread_funneled=%d\n", (int)MPI_THREAD_FUNNELED);
    printf("comm_type_shared=%d\n", (int)MPI_COMM_TYPE_SHARED);
    printf("any_tag=%d\n", (int)MPI_ANY_TAG);
    printf("tag_ub_key=%d\n", (int)MPI_TAG_UB);
    printf("int_size=%d\n", (int)sizeof(int));
    printf("double_size=%d\n", (int)sizeof(double));
    printf("float_size=%d\n", (int)sizeof(float));
    printf("status_size=%d\n", (int)sizeof(MPI_Status));
    printf("status_source_offset=%d\n", (int)offsetof(MPI_Status, MPI_SOURCE));
    printf("status_tag_offset=%d\n", (int)offsetof(MPI_Status, MPI_TAG));
    printf("status_error_offset=%d\n", (int)offsetof(MPI_Status, MPI_ERROR));
    printf("status_fields_are_int=%d\n",
           (int)(sizeof(status.MPI_SOURCE) == sizeof(int) && sizeof(status.MPI_TAG) == sizeof(int)
                 && sizeof(status.MPI_ERROR) == sizeof(int)));
    printf("handles_are_pointers=%d\n",
           (int)(sizeof(MPI_Comm) == sizeof(void *) && sizeof(MPI_Datatype) == sizeof(void *)
                 && sizeof(MPI_Info) == sizeof(void *)));
    printf("handles_are_exported_objects=%d\n",
           (int)((void *)MPI_COMM_WORLD == (void *)&ompi_mpi_comm_world
                 && (void *)MPI_DOUBLE == (void *)&ompi_mpi_double
                 && (void *)MPI_FLOAT == (void *)&ompi_mpi_float
                 && (void *)MPI_INFO_NULL == (void *)&ompi_mpi_info_null));
    return 0;
}
"##;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=MANDACARU_MPICC");
    println!("cargo:rerun-if-env-changed=MPICC");
    println!("cargo:rerun-if-env-changed=OMPI_CC");
    if std::env::var_os("CARGO_FEATURE_MPI").is_none() {
        return;
    }
    let wrapper = ["MANDACARU_MPICC", "MPICC"]
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))
        .unwrap_or_else(|| "mpicc".to_string());
    let out_dir = std::path::PathBuf::from(
        std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR for a build script"),
    );
    let facts = probe(&wrapper, &out_dir);
    check(&wrapper, &facts);
    std::fs::write(out_dir.join("mpi_abi.rs"), abi_source(&facts))
        .unwrap_or_else(|error| panic!("cannot write mpi_abi.rs: {error}"));
    link(&wrapper);
}

/// Stops the build: the library is not one the binding supports.
fn refuse(wrapper: &str, why: &str) -> ! {
    panic!(
        "the `mpi` feature of mandacaru-communications links Open MPI {OLDEST_OPEN_MPI} or \
         {NEWEST_OPEN_MPI} only: its handles are pointers to exported objects and its MPI_Status \
         has the layout the binding declares. MPICH, Intel MPI and the libraries derived from \
         MPICH are not supported. `{wrapper}`: {why}"
    )
}

/// Compiles and runs the probe with `wrapper`; the facts it printed.
fn probe(wrapper: &str, out_dir: &Path) -> HashMap<String, i64> {
    let source = out_dir.join("mpi_abi_probe.c");
    let program = out_dir.join("mpi_abi_probe");
    std::fs::write(&source, PROBE)
        .unwrap_or_else(|error| panic!("cannot write the probe: {error}"));
    let compiled = match Command::new(wrapper)
        .arg(&source)
        .arg("-o")
        .arg(&program)
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == ErrorKind::NotFound => panic!(
            "the `mpi` feature of mandacaru-communications needs an Open MPI compiler wrapper, and \
             `{wrapper}` was not found on PATH: install Open MPI or load its module, or name the \
             wrapper in MANDACARU_MPICC"
        ),
        Err(error) => refuse(wrapper, &format!("could not be started: {error}")),
    };
    if !compiled.status.success() {
        refuse(
            wrapper,
            &format!(
                "could not compile the ABI probe against its mpi.h (a library derived from MPICH \
                 fails here, and so does a wrapper whose compiler cannot link: an Open MPI \
                 wrapper runs the first `clang` or `gcc` on PATH, and OMPI_CC names another); \
                 the compiler said: {}",
                String::from_utf8_lossy(&compiled.stderr).trim()
            ),
        );
    }
    let ran = Command::new(&program).output().unwrap_or_else(|error| {
        refuse(
            wrapper,
            &format!(
                "the ABI probe it built cannot run here ({error}); the library is checked by \
                 running the probe, so a cross build is refused"
            ),
        )
    });
    if !ran.status.success() {
        refuse(wrapper, "the ABI probe it built exited with an error");
    }
    String::from_utf8_lossy(&ran.stdout)
        .lines()
        .filter_map(|line| {
            let (name, value) = line.split_once('=')?;
            Some((name.to_string(), value.trim().parse().ok()?))
        })
        .collect()
}

fn fact(wrapper: &str, facts: &HashMap<String, i64>, name: &str) -> i64 {
    *facts
        .get(name)
        .unwrap_or_else(|| refuse(wrapper, &format!("the ABI probe did not report `{name}`")))
}

/// Stops the build unless every assumption of the binding holds for the library.
fn check(wrapper: &str, facts: &HashMap<String, i64>) {
    let major = fact(wrapper, facts, "ompi_major");
    if !(OLDEST_OPEN_MPI..=NEWEST_OPEN_MPI).contains(&major) {
        refuse(
            wrapper,
            &format!(
                "is Open MPI {major}; the binding was checked against {OLDEST_OPEN_MPI} and \
                 {NEWEST_OPEN_MPI}, and another major is not trusted until it is"
            ),
        );
    }
    for (name, why) in [
        ("handles_are_pointers", "its handles are not pointers"),
        (
            "handles_are_exported_objects",
            "its MPI_COMM_WORLD, MPI_DOUBLE, MPI_FLOAT and MPI_INFO_NULL are not the addresses of \
             ompi_mpi_comm_world, ompi_mpi_double, ompi_mpi_float and ompi_mpi_info_null",
        ),
        (
            "status_fields_are_int",
            "the source, tag and error of its MPI_Status are not C ints",
        ),
    ] {
        if fact(wrapper, facts, name) != 1 {
            refuse(wrapper, why);
        }
    }
    if fact(wrapper, facts, "int_size") != std::mem::size_of::<std::ffi::c_int>() as i64 {
        refuse(wrapper, "its int is not the size of the Rust c_int");
    }
}

/// The measured constants, as the Rust source `ffi.rs` includes.
fn abi_source(facts: &HashMap<String, i64>) -> String {
    let get = |name: &str| facts[name];
    format!(
        "// Measured by build.rs against the mpi.h of the linked Open MPI.\n\
         pub const SUCCESS: c_int = {};\n\
         pub const THREAD_FUNNELED: c_int = {};\n\
         pub const COMM_TYPE_SHARED: c_int = {};\n\
         pub const ANY_TAG: c_int = {};\n\
         pub const TAG_UB_KEY: c_int = {};\n\
         pub const DOUBLE_SIZE: usize = {};\n\
         pub const FLOAT_SIZE: usize = {};\n\
         pub const STATUS_SIZE: usize = {};\n\
         pub const STATUS_SOURCE_OFFSET: usize = {};\n\
         pub const STATUS_TAG_OFFSET: usize = {};\n\
         pub const STATUS_ERROR_OFFSET: usize = {};\n",
        get("success"),
        get("thread_funneled"),
        get("comm_type_shared"),
        get("any_tag"),
        get("tag_ub_key"),
        get("double_size"),
        get("float_size"),
        get("status_size"),
        get("status_source_offset"),
        get("status_tag_offset"),
        get("status_error_offset"),
    )
}

/// The link flags of the wrapper: the libraries, and the run-time search path where it names one.
fn link(wrapper: &str) {
    let output = match Command::new(wrapper).arg("--showme:link").output() {
        Ok(output) if output.status.success() => output,
        _ => refuse(wrapper, "does not answer `--showme:link`"),
    };
    let flags: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let mut rpath: Vec<String> = Vec::new();
    let mut at = 0;
    while at < flags.len() {
        let flag = &flags[at];
        if let Some(directory) = flag.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={directory}");
        } else if let Some(library) = flag.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={library}");
        } else if let Some(directory) = flag.strip_prefix("-Wl,-rpath,") {
            rpath.push(directory.to_string());
        } else if flag == "-Wl,-rpath" || flag == "-rpath" {
            // `-Wl,-rpath -Wl,/dir`: the directory is the next flag.
            if let Some(next) = flags.get(at + 1) {
                rpath.push(next.strip_prefix("-Wl,").unwrap_or(next).to_string());
                at += 1;
            }
        }
        at += 1;
    }
    for directory in &rpath {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{directory}");
    }
    // Metadata for the build script of a crate that links a binary (`links` in Cargo.toml).
    println!("cargo:rpath={}", rpath.join(":"));
}
