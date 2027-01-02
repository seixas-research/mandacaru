//! Runtime-loaded native LAPACK symmetric/Hermitian divide-and-conquer eigensolvers
//! (`dsyevd_`, `ssyevd_`, `zheevd_`, `cheevd_`) with zero Cargo build dependencies.
//!
//! Mirrors the `dlopen` pattern of `gemm::accelerate`: probes MKL (`libmkl_rt`), OpenBLAS
//! (`libopenblas` or SciPy's bundled LP64 `libscipy_openblas-*.so`), and macOS `Accelerate`
//! once per process, falling back cleanly to Mandacaru's pure-Rust solvers when absent.
use crate::Real;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Mutex, OnceLock};

type Dsyevd = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *mut f64,
    *const c_int,
    *mut f64,
    *mut f64,
    *const c_int,
    *mut c_int,
    *const c_int,
    *mut c_int,
    usize,
    usize,
);
type Ssyevd = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *mut f32,
    *const c_int,
    *mut f32,
    *mut f32,
    *const c_int,
    *mut c_int,
    *const c_int,
    *mut c_int,
    usize,
    usize,
);
type Zheevd = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *mut Complex<f64>,
    *const c_int,
    *mut f64,
    *mut Complex<f64>,
    *const c_int,
    *mut f64,
    *const c_int,
    *mut c_int,
    *const c_int,
    *mut c_int,
    usize,
    usize,
);
type Cheevd = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *mut Complex<f32>,
    *const c_int,
    *mut f32,
    *mut Complex<f32>,
    *const c_int,
    *mut f32,
    *const c_int,
    *mut c_int,
    *const c_int,
    *mut c_int,
    usize,
    usize,
);
type SetThreads = unsafe extern "C" fn(c_int);
type GetThreads = unsafe extern "C" fn() -> c_int;
type SetThreadsLocal = unsafe extern "C" fn(c_int) -> c_int;
type Dgemm = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *const c_int,
    *const c_int,
    *const f64,
    *const f64,
    *const c_int,
    *const f64,
    *const c_int,
    *const f64,
    *mut f64,
    *const c_int,
    usize,
    usize,
);
type Sgemm = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *const c_int,
    *const c_int,
    *const f32,
    *const f32,
    *const c_int,
    *const f32,
    *const c_int,
    *const f32,
    *mut f32,
    *const c_int,
    usize,
    usize,
);
type Zgemm = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *const c_int,
    *const c_int,
    *const Complex<f64>,
    *const Complex<f64>,
    *const c_int,
    *const Complex<f64>,
    *const c_int,
    *const Complex<f64>,
    *mut Complex<f64>,
    *const c_int,
    usize,
    usize,
);
type Cgemm = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *const c_int,
    *const c_int,
    *const Complex<f32>,
    *const Complex<f32>,
    *const c_int,
    *const Complex<f32>,
    *const c_int,
    *const Complex<f32>,
    *mut Complex<f32>,
    *const c_int,
    usize,
    usize,
);
type Dsyrk = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *const c_int,
    *const f64,
    *const f64,
    *const c_int,
    *const f64,
    *mut f64,
    *const c_int,
    usize,
    usize,
);
type Ssyrk = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_int,
    *const c_int,
    *const f32,
    *const f32,
    *const c_int,
    *const f32,
    *mut f32,
    *const c_int,
    usize,
    usize,
);

struct LapackFns {
    backend_name: String,
    library_path: String,
    dsyevd: Dsyevd,
    ssyevd: Option<Ssyevd>,
    zheevd: Option<Zheevd>,
    cheevd: Option<Cheevd>,
    dgemm: Option<Dgemm>,
    sgemm: Option<Sgemm>,
    zgemm: Option<Zgemm>,
    cgemm: Option<Cgemm>,
    dsyrk: Option<Dsyrk>,
    ssyrk: Option<Ssyrk>,
    set_threads_local: Option<SetThreadsLocal>,
    set_threads_global: Option<(SetThreads, GetThreads)>,
}

// SAFETY: Function pointers live for the lifetime of the loaded dynamic library (never unloaded).
unsafe impl Send for LapackFns {}
unsafe impl Sync for LapackFns {}

static LAPACK: OnceLock<Option<LapackFns>> = OnceLock::new();
static GLOBAL_THREAD_LOCK: Mutex<()> = Mutex::new(());

#[cfg(target_os = "linux")]
#[repr(C)]
struct DlInfo {
    dli_fname: *const c_char,
    dli_fbase: *mut c_void,
    dli_sname: *const c_char,
    dli_saddr: *mut c_void,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "linux")]
fn resolve_so_path(symbol: *mut c_void, fallback: &str) -> String {
    let mut info = DlInfo {
        dli_fname: std::ptr::null(),
        dli_fbase: std::ptr::null_mut(),
        dli_sname: std::ptr::null(),
        dli_saddr: std::ptr::null_mut(),
    };
    // SAFETY: `symbol` is a valid non-null address returned by `dlsym`.
    let ok = unsafe { dladdr(symbol, &mut info) };
    if ok != 0 && !info.dli_fname.is_null() {
        // SAFETY: `dli_fname` is a valid NUL-terminated path from the dynamic linker.
        let raw = unsafe { CStr::from_ptr(info.dli_fname) }
            .to_string_lossy()
            .into_owned();
        if let Ok(canon) = std::fs::canonicalize(&raw) {
            return canon.to_string_lossy().into_owned();
        }
        return raw;
    }
    fallback.to_string()
}

#[cfg(target_os = "linux")]
fn try_load_handle(handle: *mut c_void, prefix: &str, requested_path: &str) -> Option<LapackFns> {
    let sym = |name: &str| -> *mut c_void {
        let Ok(c) = CString::new(format!("{prefix}{name}")) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `handle` is a valid dlopen handle and `c` is NUL-terminated.
        unsafe { dlsym(handle, c.as_ptr()) }
    };
    let dsy = sym("dsyevd_");
    if dsy.is_null() {
        return None;
    }
    let ssy = sym("ssyevd_");
    let zhe = sym("zheevd_");
    let che = sym("cheevd_");
    let dge = sym("dgemm_");
    let sge = sym("sgemm_");
    let zge = sym("zgemm_");
    let cge = sym("cgemm_");
    let dsyk = sym("dsyrk_");
    let ssyk = sym("ssyrk_");
    // Prefer per-thread C ABI control (`MKL_Set_Num_Threads_Local` takes `c_int` by value,
    // unlike lowercase Fortran `mkl_set_num_threads_local(const int*)`; OpenBLAS / SciPy
    // OpenBLAS `(scipy_)openblas_set_num_threads_local` also takes `c_int` by value).
    let mkl_local = unsafe { dlsym(handle, c"MKL_Set_Num_Threads_Local".as_ptr()) };
    let local_fn = if !mkl_local.is_null() {
        mkl_local
    } else {
        sym("openblas_set_num_threads_local")
    };
    let global_set = sym("openblas_set_num_threads");
    let global_get = sym("openblas_get_num_threads");
    // Guard against unoptimized Netlib reference `liblapack.so`: require an optimized backend
    // thread-control symbol unless the user explicitly forced `MANDACARU_BLAS_LIB`.
    let has_opt = !local_fn.is_null() || (!global_set.is_null() && !global_get.is_null());
    if !has_opt && std::env::var_os("MANDACARU_BLAS_LIB").is_none() {
        return None;
    }
    let library_path = resolve_so_path(dsy, requested_path);
    let lower = library_path.to_ascii_lowercase();
    let vendor = if !mkl_local.is_null() || lower.contains("mkl") {
        "Intel MKL"
    } else if prefix == "scipy_" || lower.contains("scipy_openblas") {
        "SciPy OpenBLAS"
    } else if lower.contains("openblas") || !global_set.is_null() {
        "OpenBLAS"
    } else if lower.contains("blis") {
        "BLIS"
    } else {
        "System LAPACK/BLAS"
    };
    let caps = match (!dge.is_null(), !dsyk.is_null()) {
        (true, true) => "LAPACK + BLAS/SYRK",
        (true, false) => "LAPACK + BLAS",
        _ => "LAPACK",
    };
    let backend_name = format!("{vendor} ({caps})");
    // SAFETY: Every pointer is checked non-null and matches Fortran/C LAPACK LP64 ABI.
    Some(unsafe {
        LapackFns {
            backend_name,
            library_path,
            dsyevd: std::mem::transmute::<*mut c_void, Dsyevd>(dsy),
            ssyevd: (!ssy.is_null()).then(|| std::mem::transmute::<*mut c_void, Ssyevd>(ssy)),
            zheevd: (!zhe.is_null()).then(|| std::mem::transmute::<*mut c_void, Zheevd>(zhe)),
            cheevd: (!che.is_null()).then(|| std::mem::transmute::<*mut c_void, Cheevd>(che)),
            dgemm: (!dge.is_null()).then(|| std::mem::transmute::<*mut c_void, Dgemm>(dge)),
            sgemm: (!sge.is_null()).then(|| std::mem::transmute::<*mut c_void, Sgemm>(sge)),
            zgemm: (!zge.is_null()).then(|| std::mem::transmute::<*mut c_void, Zgemm>(zge)),
            cgemm: (!cge.is_null()).then(|| std::mem::transmute::<*mut c_void, Cgemm>(cge)),
            dsyrk: (!dsyk.is_null()).then(|| std::mem::transmute::<*mut c_void, Dsyrk>(dsyk)),
            ssyrk: (!ssyk.is_null()).then(|| std::mem::transmute::<*mut c_void, Ssyrk>(ssyk)),
            set_threads_local: (!local_fn.is_null())
                .then(|| std::mem::transmute::<*mut c_void, SetThreadsLocal>(local_fn)),
            set_threads_global: (!global_set.is_null() && !global_get.is_null()).then(|| {
                (
                    std::mem::transmute::<*mut c_void, SetThreads>(global_set),
                    std::mem::transmute::<*mut c_void, GetThreads>(global_get),
                )
            }),
        }
    })
}

#[cfg(target_os = "linux")]
fn probe_linux() -> Option<LapackFns> {
    const RTLD_LAZY: c_int = 0x0001;
    const RTLD_LOCAL: c_int = 0x0000;
    const RTLD_NOLOAD: c_int = 0x0004;

    let mut candidates: Vec<(String, &'static str)> = Vec::new();
    if let Ok(explicit) = std::env::var("MANDACARU_BLAS_LIB") {
        if !explicit.is_empty() {
            let pref = if explicit.contains("scipy_openblas") {
                "scipy_"
            } else {
                ""
            };
            candidates.push((explicit, pref));
        }
    }
    for lib in [
        "libmkl_rt.so.3",
        "libmkl_rt.so.2",
        "libmkl_rt.so",
        "libopenblas.so.0",
        "libopenblas.so",
    ] {
        candidates.push((lib.to_string(), ""));
    }
    // Check already-mapped LP64 SciPy/OpenBLAS/MKL libraries in `/proc/self/maps` (Python runs).
    if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
        for line in maps.lines() {
            let Some(path) = line.split_whitespace().last() else {
                continue;
            };
            if !path.starts_with('/') || !path.ends_with(".so") && !path.contains(".so.") {
                continue;
            }
            if path.contains("libscipy_openblas-") && !path.contains("64_") {
                candidates.push((path.to_string(), "scipy_"));
            } else if path.contains("libmkl_rt.so") || path.contains("libopenblas.so") {
                candidates.push((path.to_string(), ""));
            }
        }
    }
    // Probe active Conda/venv `lib` and `scipy.libs` for standalone Rust & Python processes.
    for env_var in ["CONDA_PREFIX", "VIRTUAL_ENV"] {
        if let Ok(prefix) = std::env::var(env_var) {
            let lib_dir = std::path::Path::new(&prefix).join("lib");
            for name in ["libmkl_rt.so", "libopenblas.so.0", "libopenblas.so"] {
                let p = lib_dir.join(name);
                if p.exists() {
                    candidates.push((p.to_string_lossy().into_owned(), ""));
                }
            }
            if let Ok(entries) = std::fs::read_dir(&lib_dir) {
                for entry in entries.flatten() {
                    let fname = entry.file_name();
                    let s = fname.to_string_lossy();
                    if s.starts_with("python") {
                        let scipy_libs = entry.path().join("site-packages").join("scipy.libs");
                        if let Ok(libs) = std::fs::read_dir(scipy_libs) {
                            for lib in libs.flatten() {
                                let name = lib.file_name().to_string_lossy().into_owned();
                                if name.starts_with("libscipy_openblas-")
                                    && !name.contains("64_")
                                    && name.ends_with(".so")
                                {
                                    candidates.push((
                                        lib.path().to_string_lossy().into_owned(),
                                        "scipy_",
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (path, pref) in candidates {
        let Ok(cpath) = CString::new(path.as_str()) else {
            continue;
        };
        // Prefer `RTLD_NOLOAD` first to avoid duplicating already-mapped libs, then `RTLD_LAZY`.
        // SAFETY: `cpath` is valid NUL-terminated UTF-8; handle is intentionally leaked for process life.
        let mut handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD) };
        if handle.is_null() {
            handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        }
        if handle.is_null() {
            continue;
        }
        if let Some(fns) = try_load_handle(handle, pref, &path) {
            return Some(fns);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn probe_macos() -> Option<LapackFns> {
    let handle = (-2isize) as *mut c_void;
    unsafe {
        let dsy = dlsym(handle, c"dsyevd_$NEWLAPACK".as_ptr());
        if dsy.is_null() {
            return None;
        }
        let ssy = dlsym(handle, c"ssyevd_$NEWLAPACK".as_ptr());
        let zhe = dlsym(handle, c"zheevd_$NEWLAPACK".as_ptr());
        let che = dlsym(handle, c"cheevd_$NEWLAPACK".as_ptr());
        Some(LapackFns {
            backend_name: "Apple Accelerate (LAPACK + BLAS)".to_string(),
            library_path: "Accelerate.framework".to_string(),
            dsyevd: std::mem::transmute::<*mut c_void, Dsyevd>(dsy),
            ssyevd: (!ssy.is_null()).then(|| std::mem::transmute::<*mut c_void, Ssyevd>(ssy)),
            zheevd: (!zhe.is_null()).then(|| std::mem::transmute::<*mut c_void, Zheevd>(zhe)),
            cheevd: (!che.is_null()).then(|| std::mem::transmute::<*mut c_void, Cheevd>(che)),
            dgemm: None,
            sgemm: None,
            zgemm: None,
            cgemm: None,
            dsyrk: None,
            ssyrk: None,
            set_threads_local: None,
            set_threads_global: None,
        })
    }
}

fn fns() -> Option<&'static LapackFns> {
    LAPACK
        .get_or_init(|| {
            #[cfg(target_os = "linux")]
            {
                probe_linux()
            }
            #[cfg(target_os = "macos")]
            {
                probe_macos()
            }
            #[cfg(not(any(target_os = "linux", target_os = "macos")))]
            {
                None
            }
        })
        .as_ref()
}

/// Active native BLAS / LAPACK backend description and resolved shared-library path.
pub(crate) fn backend_info() -> (String, String) {
    match fns() {
        Some(f) => (f.backend_name.clone(), f.library_path.clone()),
        None => ("Pure Rust (built-in)".to_string(), String::new()),
    }
}

/// Optimal LAPACK thread count: obeys active Mandacaru policy width, capped at half of logical
/// CPUs (`<= 12`) to avoid SMT barrier regression in OpenBLAS `dsyevd` (24 threads is 8x slower
/// than 12 threads on 12C/24T CPUs). Runs single-threaded inside a Rayon worker lane to avoid
/// nested oversubscription.
fn target_threads() -> c_int {
    let logical = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let phys_cap = if logical >= 8 {
        (logical / 2).clamp(4, 16)
    } else {
        logical
    };
    let want = mandacaru_kernels::runtime::parallelism().clamp(1, phys_cap);
    c_int::try_from(want).unwrap_or(1)
}

fn with_lapack_threads<R>(f: &'static LapackFns, body: impl FnOnce() -> R) -> R {
    let nt = target_threads();
    if let Some(set_local) = f.set_threads_local {
        // SAFETY: per-thread thread count setter, restored via RAII drop.
        let prev = unsafe { set_local(nt) };
        struct RestoreLocal(SetThreadsLocal, c_int);
        impl Drop for RestoreLocal {
            fn drop(&mut self) {
                unsafe {
                    (self.0)(self.1);
                }
            }
        }
        let _guard = RestoreLocal(set_local, prev);
        return body();
    }
    if let Some((set_g, get_g)) = f.set_threads_global {
        let _lock = GLOBAL_THREAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = unsafe { get_g() };
        unsafe { set_g(nt) };
        struct RestoreGlobal(SetThreads, c_int);
        impl Drop for RestoreGlobal {
            fn drop(&mut self) {
                unsafe {
                    (self.0)(self.1);
                }
            }
        }
        let _guard = RestoreGlobal(set_g, prev);
        return body();
    }
    body()
}

/// Real symmetric divide-and-conquer eigensolver (`dsyevd_` / `ssyevd_`), reading the lower
/// triangle of `matrix`. Returns `None` if no optimized LAPACK is loaded or LAPACK fails.
pub(crate) fn syevd<T: Real>(matrix: &DMatrix<T>) -> Option<(DVector<T>, DMatrix<T>)> {
    let f = fns()?;
    let n = matrix.nrows();
    if n == 0 || n != matrix.ncols() {
        return None;
    }
    let n_i = c_int::try_from(n).ok()?;
    let jobz = b'V' as c_char;
    let uplo = b'L' as c_char;

    if std::mem::size_of::<T>() == 8 {
        let mut a: Vec<f64> = matrix.iter().map(|v| v.report()).collect();
        let mut w = vec![0.0_f64; n];
        let mut work_q = 0.0_f64;
        let mut iwork_q: c_int = 0;
        let neg1: c_int = -1;
        let mut info: c_int = 0;
        with_lapack_threads(f, || unsafe {
            (f.dsyevd)(
                &jobz,
                &uplo,
                &n_i,
                a.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                &mut work_q,
                &neg1,
                &mut iwork_q,
                &neg1,
                &mut info,
                1,
                1,
            );
            if info != 0 {
                return;
            }
            let lwork = (work_q as usize).max(1 + 6 * n + 2 * n * n);
            let liwork = (iwork_q as usize).max(3 + 5 * n);
            let Ok(lwork_i) = c_int::try_from(lwork) else {
                info = -1;
                return;
            };
            let Ok(liwork_i) = c_int::try_from(liwork) else {
                info = -1;
                return;
            };
            let mut work = vec![0.0_f64; lwork];
            let mut iwork = vec![0 as c_int; liwork];
            (f.dsyevd)(
                &jobz,
                &uplo,
                &n_i,
                a.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork_i,
                iwork.as_mut_ptr(),
                &liwork_i,
                &mut info,
                1,
                1,
            );
        });
        if info != 0 || w.iter().any(|v| !v.is_finite()) || a.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let vals = DVector::from_iterator(n, w.into_iter().map(T::constant));
        let vecs = DMatrix::from_iterator(n, n, a.into_iter().map(T::constant));
        return Some((vals, vecs));
    }

    if std::mem::size_of::<T>() == 4 {
        let ssyevd = f.ssyevd?;
        let mut a: Vec<f32> = matrix.iter().map(|v| v.report() as f32).collect();
        let mut w = vec![0.0_f32; n];
        let mut work_q = 0.0_f32;
        let mut iwork_q: c_int = 0;
        let neg1: c_int = -1;
        let mut info: c_int = 0;
        with_lapack_threads(f, || unsafe {
            ssyevd(
                &jobz,
                &uplo,
                &n_i,
                a.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                &mut work_q,
                &neg1,
                &mut iwork_q,
                &neg1,
                &mut info,
                1,
                1,
            );
            if info != 0 {
                return;
            }
            let lwork = (work_q as usize).max(1 + 6 * n + 2 * n * n);
            let liwork = (iwork_q as usize).max(3 + 5 * n);
            let Ok(lwork_i) = c_int::try_from(lwork) else {
                info = -1;
                return;
            };
            let Ok(liwork_i) = c_int::try_from(liwork) else {
                info = -1;
                return;
            };
            let mut work = vec![0.0_f32; lwork];
            let mut iwork = vec![0 as c_int; liwork];
            ssyevd(
                &jobz,
                &uplo,
                &n_i,
                a.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork_i,
                iwork.as_mut_ptr(),
                &liwork_i,
                &mut info,
                1,
                1,
            );
        });
        if info != 0 || w.iter().any(|v| !v.is_finite()) || a.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let vals = DVector::from_iterator(n, w.into_iter().map(|v| T::constant(f64::from(v))));
        let vecs = DMatrix::from_iterator(n, n, a.into_iter().map(|v| T::constant(f64::from(v))));
        return Some((vals, vecs));
    }
    None
}

/// Complex Hermitian divide-and-conquer eigensolver (`zheevd_` / `cheevd_`), reading the lower
/// triangle of `matrix`. Returns `None` if no optimized LAPACK is loaded or LAPACK fails.
pub(crate) fn heevd<T: Real>(
    matrix: &DMatrix<Complex<T>>,
) -> Option<(DVector<T>, DMatrix<Complex<T>>)> {
    let f = fns()?;
    let n = matrix.nrows();
    if n == 0 || n != matrix.ncols() {
        return None;
    }
    let n_i = c_int::try_from(n).ok()?;
    let jobz = b'V' as c_char;
    let uplo = b'L' as c_char;

    if std::mem::size_of::<T>() == 8 {
        let zheevd = f.zheevd?;
        let mut a: Vec<Complex<f64>> = matrix
            .iter()
            .map(|z| Complex::new(z.re.report(), z.im.report()))
            .collect();
        let mut w = vec![0.0_f64; n];
        let mut work_q = Complex::new(0.0_f64, 0.0);
        let mut rwork_q = 0.0_f64;
        let mut iwork_q: c_int = 0;
        let neg1: c_int = -1;
        let mut info: c_int = 0;
        with_lapack_threads(f, || unsafe {
            zheevd(
                &jobz,
                &uplo,
                &n_i,
                a.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                &mut work_q,
                &neg1,
                &mut rwork_q,
                &neg1,
                &mut iwork_q,
                &neg1,
                &mut info,
                1,
                1,
            );
            if info != 0 {
                return;
            }
            let lwork = (work_q.re as usize).max(2 * n + n * n);
            let lrwork = (rwork_q as usize).max(1 + 5 * n + 2 * n * n);
            let liwork = (iwork_q as usize).max(3 + 5 * n);
            let (Ok(lwork_i), Ok(lrwork_i), Ok(liwork_i)) = (
                c_int::try_from(lwork),
                c_int::try_from(lrwork),
                c_int::try_from(liwork),
            ) else {
                info = -1;
                return;
            };
            let mut work = vec![Complex::new(0.0_f64, 0.0); lwork];
            let mut rwork = vec![0.0_f64; lrwork];
            let mut iwork = vec![0 as c_int; liwork];
            zheevd(
                &jobz,
                &uplo,
                &n_i,
                a.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork_i,
                rwork.as_mut_ptr(),
                &lrwork_i,
                iwork.as_mut_ptr(),
                &liwork_i,
                &mut info,
                1,
                1,
            );
        });
        if info != 0
            || w.iter().any(|v| !v.is_finite())
            || a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return None;
        }
        let vals = DVector::from_iterator(n, w.into_iter().map(T::constant));
        let vecs = DMatrix::from_iterator(
            n,
            n,
            a.into_iter()
                .map(|z| Complex::new(T::constant(z.re), T::constant(z.im))),
        );
        return Some((vals, vecs));
    }

    if std::mem::size_of::<T>() == 4 {
        let cheevd = f.cheevd?;
        let mut a: Vec<Complex<f32>> = matrix
            .iter()
            .map(|z| Complex::new(z.re.report() as f32, z.im.report() as f32))
            .collect();
        let mut w = vec![0.0_f32; n];
        let mut work_q = Complex::new(0.0_f32, 0.0);
        let mut rwork_q = 0.0_f32;
        let mut iwork_q: c_int = 0;
        let neg1: c_int = -1;
        let mut info: c_int = 0;
        with_lapack_threads(f, || unsafe {
            cheevd(
                &jobz,
                &uplo,
                &n_i,
                a.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                &mut work_q,
                &neg1,
                &mut rwork_q,
                &neg1,
                &mut iwork_q,
                &neg1,
                &mut info,
                1,
                1,
            );
            if info != 0 {
                return;
            }
            let lwork = (work_q.re as usize).max(2 * n + n * n);
            let lrwork = (rwork_q as usize).max(1 + 5 * n + 2 * n * n);
            let liwork = (iwork_q as usize).max(3 + 5 * n);
            let (Ok(lwork_i), Ok(lrwork_i), Ok(liwork_i)) = (
                c_int::try_from(lwork),
                c_int::try_from(lrwork),
                c_int::try_from(liwork),
            ) else {
                info = -1;
                return;
            };
            let mut work = vec![Complex::new(0.0_f32, 0.0); lwork];
            let mut rwork = vec![0.0_f32; lrwork];
            let mut iwork = vec![0 as c_int; liwork];
            cheevd(
                &jobz,
                &uplo,
                &n_i,
                a.as_mut_ptr(),
                &n_i,
                w.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork_i,
                rwork.as_mut_ptr(),
                &lrwork_i,
                iwork.as_mut_ptr(),
                &liwork_i,
                &mut info,
                1,
                1,
            );
        });
        if info != 0
            || w.iter().any(|v| !v.is_finite())
            || a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return None;
        }
        let vals = DVector::from_iterator(n, w.into_iter().map(|v| T::constant(f64::from(v))));
        let vecs = DMatrix::from_iterator(
            n,
            n,
            a.into_iter()
                .map(|z| Complex::new(T::constant(f64::from(z.re)), T::constant(f64::from(z.im)))),
        );
        return Some((vals, vecs));
    }
    None
}

/// Single-threaded per-thread native BLAS `dgemm_` (`C = alpha op(A) B + beta C`) on the calling
/// thread without mutating process-wide thread state. Returns `true` when executed by native BLAS.
#[cfg(target_os = "linux")]
pub(crate) fn dgemm_local(
    transpose_a: bool,
    a: &crate::gemm::MatrixRef<'_, f64>,
    b: &crate::gemm::MatrixRef<'_, f64>,
    c: &mut crate::gemm::MatrixMut<'_, f64>,
    alpha: f64,
    beta: f64,
) -> bool {
    let Some(f) = fns() else { return false };
    let (Some(dgemm), Some(set_local)) = (f.dgemm, f.set_threads_local) else {
        return false;
    };
    let (Ok(m), Ok(n), Ok(k), Ok(lda), Ok(ldb), Ok(ldc)) = (
        c_int::try_from(c.rows),
        c_int::try_from(c.columns),
        c_int::try_from(b.rows),
        c_int::try_from(a.leading),
        c_int::try_from(b.leading),
        c_int::try_from(c.leading),
    ) else {
        return false;
    };
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let transa = (if transpose_a { b'T' } else { b'N' }) as c_char;
    let transb = b'N' as c_char;
    // SAFETY: Dimensions and strides are validated by caller; per-thread thread count is set to 1
    // and restored immediately so Rayon callers never oversubscribe or touch global BLAS state.
    unsafe {
        let prev = set_local(1);
        dgemm(
            &transa,
            &transb,
            &m,
            &n,
            &k,
            &alpha,
            a.values.as_ptr(),
            &lda,
            b.values.as_ptr(),
            &ldb,
            &beta,
            c.values.as_mut_ptr(),
            &ldc,
            1,
            1,
        );
        if prev != 1 {
            set_local(prev);
        }
    }
    true
}

/// Single-threaded per-thread native BLAS `sgemm_` (`C = alpha op(A) B + beta C`).
#[cfg(target_os = "linux")]
pub(crate) fn sgemm_local(
    transpose_a: bool,
    a: &crate::gemm::MatrixRef<'_, f32>,
    b: &crate::gemm::MatrixRef<'_, f32>,
    c: &mut crate::gemm::MatrixMut<'_, f32>,
    alpha: f32,
    beta: f32,
) -> bool {
    let Some(f) = fns() else { return false };
    let (Some(sgemm), Some(set_local)) = (f.sgemm, f.set_threads_local) else {
        return false;
    };
    let (Ok(m), Ok(n), Ok(k), Ok(lda), Ok(ldb), Ok(ldc)) = (
        c_int::try_from(c.rows),
        c_int::try_from(c.columns),
        c_int::try_from(b.rows),
        c_int::try_from(a.leading),
        c_int::try_from(b.leading),
        c_int::try_from(c.leading),
    ) else {
        return false;
    };
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let transa = (if transpose_a { b'T' } else { b'N' }) as c_char;
    let transb = b'N' as c_char;
    unsafe {
        let prev = set_local(1);
        sgemm(
            &transa,
            &transb,
            &m,
            &n,
            &k,
            &alpha,
            a.values.as_ptr(),
            &lda,
            b.values.as_ptr(),
            &ldb,
            &beta,
            c.values.as_mut_ptr(),
            &ldc,
            1,
            1,
        );
        if prev != 1 {
            set_local(prev);
        }
    }
    true
}

/// Single-threaded per-thread native BLAS `zgemm_` (`C = alpha op(A) B + beta C`).
#[cfg(target_os = "linux")]
pub(crate) fn zgemm_local(
    adjoint_a: bool,
    a: &crate::gemm::ComplexRef<'_, f64>,
    b: &crate::gemm::ComplexRef<'_, f64>,
    c: &mut crate::gemm::ComplexMut<'_, f64>,
    alpha: Complex<f64>,
    beta: Complex<f64>,
) -> bool {
    let Some(f) = fns() else { return false };
    let (Some(zgemm), Some(set_local)) = (f.zgemm, f.set_threads_local) else {
        return false;
    };
    let (Ok(m), Ok(n), Ok(k), Ok(lda), Ok(ldb), Ok(ldc)) = (
        c_int::try_from(c.rows),
        c_int::try_from(c.columns),
        c_int::try_from(b.rows),
        c_int::try_from(a.leading),
        c_int::try_from(b.leading),
        c_int::try_from(c.leading),
    ) else {
        return false;
    };
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let transa = (if adjoint_a { b'C' } else { b'N' }) as c_char;
    let transb = b'N' as c_char;
    unsafe {
        let prev = set_local(1);
        zgemm(
            &transa,
            &transb,
            &m,
            &n,
            &k,
            &alpha,
            a.values.as_ptr(),
            &lda,
            b.values.as_ptr(),
            &ldb,
            &beta,
            c.values.as_mut_ptr(),
            &ldc,
            1,
            1,
        );
        if prev != 1 {
            set_local(prev);
        }
    }
    true
}

/// Single-threaded per-thread native BLAS `cgemm_` (`C = alpha op(A) B + beta C`).
#[cfg(target_os = "linux")]
pub(crate) fn cgemm_local(
    adjoint_a: bool,
    a: &crate::gemm::ComplexRef<'_, f32>,
    b: &crate::gemm::ComplexRef<'_, f32>,
    c: &mut crate::gemm::ComplexMut<'_, f32>,
    alpha: Complex<f32>,
    beta: Complex<f32>,
) -> bool {
    let Some(f) = fns() else { return false };
    let (Some(cgemm), Some(set_local)) = (f.cgemm, f.set_threads_local) else {
        return false;
    };
    let (Ok(m), Ok(n), Ok(k), Ok(lda), Ok(ldb), Ok(ldc)) = (
        c_int::try_from(c.rows),
        c_int::try_from(c.columns),
        c_int::try_from(b.rows),
        c_int::try_from(a.leading),
        c_int::try_from(b.leading),
        c_int::try_from(c.leading),
    ) else {
        return false;
    };
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let transa = (if adjoint_a { b'C' } else { b'N' }) as c_char;
    let transb = b'N' as c_char;
    unsafe {
        let prev = set_local(1);
        cgemm(
            &transa,
            &transb,
            &m,
            &n,
            &k,
            &alpha,
            a.values.as_ptr(),
            &lda,
            b.values.as_ptr(),
            &ldb,
            &beta,
            c.values.as_mut_ptr(),
            &ldc,
            1,
            1,
        );
        if prev != 1 {
            set_local(prev);
        }
    }
    true
}

/// Single-threaded per-thread native BLAS `dgemm_` with `transa = 'N', transb = 'T'`
/// (`C = alpha * A * B^T + beta * C`, `A` is `m x k`, `B` is `n x k`).
#[cfg(target_os = "linux")]
pub(crate) fn dgemm_nt_local(
    a: &crate::gemm::MatrixRef<'_, f64>,
    b: &crate::gemm::MatrixRef<'_, f64>,
    c: &mut crate::gemm::MatrixMut<'_, f64>,
    alpha: f64,
    beta: f64,
) -> bool {
    let Some(f) = fns() else { return false };
    let (Some(dgemm), Some(set_local)) = (f.dgemm, f.set_threads_local) else {
        return false;
    };
    let (Ok(m), Ok(n), Ok(k), Ok(lda), Ok(ldb), Ok(ldc)) = (
        c_int::try_from(c.rows),
        c_int::try_from(c.columns),
        c_int::try_from(a.columns),
        c_int::try_from(a.leading),
        c_int::try_from(b.leading),
        c_int::try_from(c.leading),
    ) else {
        return false;
    };
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let transa = b'N' as c_char;
    let transb = b'T' as c_char;
    unsafe {
        let prev = set_local(1);
        dgemm(
            &transa,
            &transb,
            &m,
            &n,
            &k,
            &alpha,
            a.values.as_ptr(),
            &lda,
            b.values.as_ptr(),
            &ldb,
            &beta,
            c.values.as_mut_ptr(),
            &ldc,
            1,
            1,
        );
        if prev != 1 {
            set_local(prev);
        }
    }
    true
}

/// Single-threaded per-thread native BLAS `sgemm_` with `transa = 'N', transb = 'T'`.
#[cfg(target_os = "linux")]
pub(crate) fn sgemm_nt_local(
    a: &crate::gemm::MatrixRef<'_, f32>,
    b: &crate::gemm::MatrixRef<'_, f32>,
    c: &mut crate::gemm::MatrixMut<'_, f32>,
    alpha: f32,
    beta: f32,
) -> bool {
    let Some(f) = fns() else { return false };
    let (Some(sgemm), Some(set_local)) = (f.sgemm, f.set_threads_local) else {
        return false;
    };
    let (Ok(m), Ok(n), Ok(k), Ok(lda), Ok(ldb), Ok(ldc)) = (
        c_int::try_from(c.rows),
        c_int::try_from(c.columns),
        c_int::try_from(a.columns),
        c_int::try_from(a.leading),
        c_int::try_from(b.leading),
        c_int::try_from(c.leading),
    ) else {
        return false;
    };
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let transa = b'N' as c_char;
    let transb = b'T' as c_char;
    unsafe {
        let prev = set_local(1);
        sgemm(
            &transa,
            &transb,
            &m,
            &n,
            &k,
            &alpha,
            a.values.as_ptr(),
            &lda,
            b.values.as_ptr(),
            &ldb,
            &beta,
            c.values.as_mut_ptr(),
            &ldc,
            1,
            1,
        );
        if prev != 1 {
            set_local(prev);
        }
    }
    true
}

/// Single-threaded per-thread native BLAS `dsyrk_` (`C = alpha * A * A^T + beta * C`, lower
/// triangle `'L'`). Halves FLOPs vs `dgemm_` for symmetric quadrature updates.
#[cfg(target_os = "linux")]
pub(crate) fn dsyrk_local(
    a: &crate::gemm::MatrixRef<'_, f64>,
    c: &mut crate::gemm::MatrixMut<'_, f64>,
    alpha: f64,
    beta: f64,
) -> bool {
    let Some(f) = fns() else { return false };
    let (Some(dsyrk), Some(set_local)) = (f.dsyrk, f.set_threads_local) else {
        return false;
    };
    let (Ok(n), Ok(k), Ok(lda), Ok(ldc)) = (
        c_int::try_from(c.rows),
        c_int::try_from(a.columns),
        c_int::try_from(a.leading),
        c_int::try_from(c.leading),
    ) else {
        return false;
    };
    if n == 0 || k == 0 || c.rows != c.columns || a.rows != c.rows {
        return false;
    }
    let uplo = b'L' as c_char;
    let trans = b'N' as c_char;
    unsafe {
        let prev = set_local(1);
        dsyrk(
            &uplo,
            &trans,
            &n,
            &k,
            &alpha,
            a.values.as_ptr(),
            &lda,
            &beta,
            c.values.as_mut_ptr(),
            &ldc,
            1,
            1,
        );
        if prev != 1 {
            set_local(prev);
        }
    }
    true
}

/// Single-threaded per-thread native BLAS `ssyrk_` (`C = alpha * A * A^T + beta * C`, lower
/// triangle `'L'`).
#[cfg(target_os = "linux")]
pub(crate) fn ssyrk_local(
    a: &crate::gemm::MatrixRef<'_, f32>,
    c: &mut crate::gemm::MatrixMut<'_, f32>,
    alpha: f32,
    beta: f32,
) -> bool {
    let Some(f) = fns() else { return false };
    let (Some(ssyrk), Some(set_local)) = (f.ssyrk, f.set_threads_local) else {
        return false;
    };
    let (Ok(n), Ok(k), Ok(lda), Ok(ldc)) = (
        c_int::try_from(c.rows),
        c_int::try_from(a.columns),
        c_int::try_from(a.leading),
        c_int::try_from(c.leading),
    ) else {
        return false;
    };
    if n == 0 || k == 0 || c.rows != c.columns || a.rows != c.rows {
        return false;
    }
    let uplo = b'L' as c_char;
    let trans = b'N' as c_char;
    unsafe {
        let prev = set_local(1);
        ssyrk(
            &uplo,
            &trans,
            &n,
            &k,
            &alpha,
            a.values.as_ptr(),
            &lda,
            &beta,
            c.values.as_mut_ptr(),
            &ldc,
            1,
            1,
        );
        if prev != 1 {
            set_local(prev);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lapack_syevd_and_heevd_if_present_are_exact() {
        let n = 64;
        let a = DMatrix::<f64>::from_fn(n, n, |i, j| {
            let d = (i as f64 - j as f64).abs();
            (-0.15 * d * d).exp() + if i == j { 0.1 * i as f64 } else { 0.0 }
        });
        if let Some((w, v)) = syevd(&a) {
            let av = &a * &v;
            let mut max_err = 0.0_f64;
            for j in 0..n {
                for i in 0..n {
                    max_err = max_err.max((av[(i, j)] - w[j] * v[(i, j)]).abs());
                }
            }
            assert!(max_err < 1e-12, "syevd residual too large: {max_err}");
        }
        let h = DMatrix::<Complex<f64>>::from_fn(n, n, |i, j| {
            let im = if i > j {
                0.05 / (1.0 + (i - j) as f64)
            } else if i < j {
                -0.05 / (1.0 + (j - i) as f64)
            } else {
                0.0
            };
            Complex::new(a[(i, j)], im)
        });
        if let Some((w, v)) = heevd(&h) {
            let hv = &h * &v;
            let mut max_err = 0.0_f64;
            for j in 0..n {
                for i in 0..n {
                    max_err = max_err.max((hv[(i, j)] - v[(i, j)] * w[j]).norm());
                }
            }
            assert!(max_err < 1e-12, "heevd residual too large: {max_err}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn blas_dgemm_local_matches_reference() {
        let (m, n, k) = (29, 23, 19);
        let a = DMatrix::<f64>::from_fn(m, k, |i, j| ((i * 7 + j * 3) as f64).sin());
        let b = DMatrix::<f64>::from_fn(k, n, |i, j| ((i * 5 + j * 11) as f64).cos());
        let mut c = DMatrix::<f64>::from_fn(m, n, |i, j| 0.25 * (i + j) as f64);
        let expected = &a * &b * 1.5 + &c * 0.5;
        let ok = dgemm_local(
            false,
            &crate::gemm::MatrixRef::from_slice(a.as_slice(), m, k),
            &crate::gemm::MatrixRef::from_slice(b.as_slice(), k, n),
            &mut crate::gemm::MatrixMut::from_slice(c.as_mut_slice(), m, n),
            1.5,
            0.5,
        );
        if ok {
            let max_err = (&c - &expected).abs().max();
            assert!(max_err < 1e-12, "dgemm_local error too large: {max_err}");
        }
        // Verify dgemm_nt_local (`A * B^T`) and dsyrk_local (`A * A^T`, lower triangle).
        let bt = b.transpose();
        let mut c_nt = DMatrix::<f64>::zeros(m, n);
        if dgemm_nt_local(
            &crate::gemm::MatrixRef::from_slice(a.as_slice(), m, k),
            &crate::gemm::MatrixRef::from_slice(bt.as_slice(), n, k),
            &mut crate::gemm::MatrixMut::from_slice(c_nt.as_mut_slice(), m, n),
            1.0,
            0.0,
        ) {
            let err = (&c_nt - &a * &b).abs().max();
            assert!(err < 1e-12, "dgemm_nt_local error too large: {err}");
        }
        let mut c_syrk = DMatrix::<f64>::zeros(m, m);
        if dsyrk_local(
            &crate::gemm::MatrixRef::from_slice(a.as_slice(), m, k),
            &mut crate::gemm::MatrixMut::from_slice(c_syrk.as_mut_slice(), m, m),
            -1.0,
            0.0,
        ) {
            let ref_aat = -(&a * a.transpose());
            let mut max_err = 0.0_f64;
            for j in 0..m {
                for i in j..m {
                    max_err = max_err.max((c_syrk[(i, j)] - ref_aat[(i, j)]).abs());
                }
            }
            assert!(max_err < 1e-12, "dsyrk_local error too large: {max_err}");
        }
    }
}
