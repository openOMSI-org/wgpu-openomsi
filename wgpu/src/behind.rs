//! Work handed over to another thread that everything else on the queue comes after.
//!
//! An application may finish, submit and present a frame on a thread of its own while it
//! prepares the next one. Whatever would then slip into the queue in between (a buffer
//! written, a map, a surface texture acquired) waits here for that work to be done.

use core::sync::atomic::{AtomicUsize, Ordering};
use std::cell::Cell;
use std::sync::{Condvar, Mutex};

static PENDING: AtomicUsize = AtomicUsize::new(0);
static LOCK: Mutex<()> = Mutex::new(());
static DONE: Condvar = Condvar::new();

std::thread_local! {
    static OWN: Cell<bool> = const { Cell::new(false) };
}

/// Work about to be handed over, made on the thread that hands it over.
#[derive(Debug)]
#[must_use]
pub struct Behind(());

impl Behind {
    /// From here on the queue is held for this work.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        PENDING.fetch_add(1, Ordering::Release);
        Self(())
    }

    /// Does the work; the queue is free again afterwards, even if `f` panics.
    pub fn run<R>(self, f: impl FnOnce() -> R) -> R {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                OWN.set(false);
            }
        }
        OWN.set(true);
        let _reset = Reset;
        f()
    }
}

impl Drop for Behind {
    fn drop(&mut self) {
        if PENDING.fetch_sub(1, Ordering::Release) == 1 {
            drop(LOCK.lock());
            DONE.notify_all();
        }
    }
}

/// Waits for the work handed over.
#[inline]
pub fn wait() {
    if PENDING.load(Ordering::Acquire) != 0 {
        wait_for_it();
    }
}

#[cold]
fn wait_for_it() {
    if OWN.get() {
        return;
    }
    static N: AtomicUsize = AtomicUsize::new(0);
    static NS: AtomicUsize = AtomicUsize::new(0);
    struct Count(std::time::Instant);
    impl Drop for Count {
        fn drop(&mut self) {
            NS.fetch_add(self.0.elapsed().as_nanos() as usize, Ordering::Relaxed);
        }
    }
    let _count = Count(std::time::Instant::now());
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n % 997 == 996 {
        std::eprintln!(
            "BEHIND waits {n} mean {} ns, thread {:?}\n{}",
            NS.load(Ordering::Relaxed) / n,
            std::thread::current().name(),
            std::backtrace::Backtrace::force_capture()
        );
    }
    for _ in 0..2000 {
        if PENDING.load(Ordering::Acquire) == 0 {
            return;
        }
        core::hint::spin_loop();
    }
    let mut lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    while PENDING.load(Ordering::Acquire) != 0 {
        lock = DONE.wait(lock).unwrap_or_else(|e| e.into_inner());
    }
}
