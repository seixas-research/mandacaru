//! Fast `SIGINT` (`Ctrl+C`) cancellation for long-running detached Rust kernels.
//!
//! While Rust runs inside `py.detach(...)`, CPython's signal handler sets its internal tripped
//! flag on `SIGINT`, which Python cannot turn into `KeyboardInterrupt` until the GIL is
//! re-acquired. [`SignalCancelGuard`] chains an async-signal-safe POSIX `SIGINT` handler that
//! immediately flips [`mandacaru_math::context::set_global_cancel`] **and** forwards the signal
//! to CPython's handler. Rust inner loops poll `ctx.check_cancelled()` with a single relaxed
//! atomic load (~1 ns) and unwind promptly, restoring the original handler on exit.

use mandacaru_math::{Context, Error};
use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;

#[cfg(unix)]
mod unix {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct Installed {
        depth: usize,
        active: bool,
        old_act: libc::sigaction,
    }

    static GUARD_STATE: Mutex<Option<Installed>> = Mutex::new(None);
    static PREV_HANDLER: AtomicUsize = AtomicUsize::new(0);
    static PREV_IS_SIGINFO: AtomicBool = AtomicBool::new(false);

    extern "C" fn sigint_handler(
        sig: libc::c_int,
        info: *mut libc::siginfo_t,
        uctx: *mut libc::c_void,
    ) {
        // Async-signal-safe: single atomic store + chain to saved CPython handler.
        mandacaru_math::context::set_global_cancel(true);
        let prev = PREV_HANDLER.load(Ordering::Relaxed);
        if prev != 0 && prev != libc::SIG_DFL && prev != libc::SIG_IGN {
            if PREV_IS_SIGINFO.load(Ordering::Relaxed) {
                let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) =
                    unsafe { std::mem::transmute(prev) };
                f(sig, info, uctx);
            } else {
                let f: extern "C" fn(libc::c_int) = unsafe { std::mem::transmute(prev) };
                f(sig);
            }
        }
    }

    pub(super) fn acquire() {
        let mut guard = GUARD_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = guard.as_mut() {
            state.depth += 1;
            return;
        }
        mandacaru_math::context::set_global_cancel(false);
        let mut old_act: libc::sigaction = unsafe { std::mem::zeroed() };
        let got = unsafe { libc::sigaction(libc::SIGINT, std::ptr::null(), &mut old_act) };
        let mut active = false;
        if got == 0 {
            let prev = old_act.sa_sigaction;
            // Respect SIG_IGN and SIG_DFL; only chain when a real handler (e.g. CPython's) is set.
            if prev != libc::SIG_IGN && prev != libc::SIG_DFL {
                PREV_HANDLER.store(prev, Ordering::SeqCst);
                PREV_IS_SIGINFO.store((old_act.sa_flags & libc::SA_SIGINFO) != 0, Ordering::SeqCst);
                let mut new_act: libc::sigaction = unsafe { std::mem::zeroed() };
                new_act.sa_sigaction = sigint_handler as *const () as usize;
                new_act.sa_flags = libc::SA_SIGINFO;
                unsafe {
                    libc::sigemptyset(&mut new_act.sa_mask);
                    if libc::sigaction(libc::SIGINT, &new_act, std::ptr::null_mut()) == 0 {
                        active = true;
                    }
                }
            }
        }
        *guard = Some(Installed {
            depth: 1,
            active,
            old_act,
        });
    }

    pub(super) fn release() {
        let mut guard = GUARD_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = guard.as_mut() else {
            return;
        };
        if state.depth > 1 {
            state.depth -= 1;
            return;
        }
        let installed = guard.take().unwrap();
        if installed.active {
            unsafe {
                let _ = libc::sigaction(libc::SIGINT, &installed.old_act, std::ptr::null_mut());
            }
            PREV_HANDLER.store(0, Ordering::SeqCst);
            PREV_IS_SIGINFO.store(false, Ordering::SeqCst);
        }
        mandacaru_math::context::set_global_cancel(false);
    }
}

/// RAII guard that activates fast `SIGINT` cancellation while held.
pub(crate) struct SignalCancelGuard {
    _private: (),
}

impl SignalCancelGuard {
    pub(crate) fn enter(ctx: &Context) -> Self {
        ctx.clear_cancel();
        #[cfg(unix)]
        unix::acquire();
        Self { _private: () }
    }
}

impl Drop for SignalCancelGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        unix::release();
    }
}

/// Run a fallible native closure detached from the GIL with fast `SIGINT` (`Ctrl+C`) cancellation.
pub(crate) fn detach_cancellable<T, F>(py: Python<'_>, ctx: &Context, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> mandacaru_math::Result<T> + Send,
{
    let _guard = SignalCancelGuard::enter(ctx);
    let result = py.detach(f);
    drop(_guard);
    match result {
        Ok(value) => {
            py.check_signals()?;
            Ok(value)
        }
        Err(Error::Cancelled) => {
            py.check_signals()?;
            Err(PyKeyboardInterrupt::new_err(""))
        }
        Err(err) => Err(super::arrays::error(err)),
    }
}
