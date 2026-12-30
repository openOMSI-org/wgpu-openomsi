//! Work handed over to another thread that everything else on the queue comes after.
//!
//! An application may finish, submit and present a frame on a thread of its own while it
//! prepares the next one. Whatever would then slip into the queue in between (a buffer
//! written, a map, a surface texture acquired) waits here for that work to be done.

use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use core::time::Duration;
use std::sync::{Condvar, Mutex, OnceLock};

static PENDING: AtomicUsize = AtomicUsize::new(0);
static LOCK: Mutex<()> = Mutex::new(());
static DONE: Condvar = Condvar::new();
static MEANWHILE: OnceLock<fn()> = OnceLock::new();

std::thread_local! {
    static OWN: Cell<bool> = const { Cell::new(false) };
}

/// Work about to be handed over, made on the thread that hands it over.
#[derive(Debug)]
#[must_use]
pub struct Behind(());

impl Behind {
    /// From here on the queue is held for this work.
    #[expect(clippy::new_without_default)]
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

/// What a thread that waits does now and then: on Windows a present may send its window
/// messages, and never end if that window's thread does not answer them. Set once.
pub fn meanwhile(f: fn()) {
    let _ = MEANWHILE.set(f);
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
    for _ in 0..2000 {
        if PENDING.load(Ordering::Acquire) == 0 {
            return;
        }
        core::hint::spin_loop();
    }
    let mut lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    while PENDING.load(Ordering::Acquire) != 0 {
        let Some(meanwhile) = MEANWHILE.get() else {
            lock = DONE.wait(lock).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        lock = DONE
            .wait_timeout(lock, Duration::from_millis(2))
            .unwrap_or_else(|e| e.into_inner())
            .0;
        if PENDING.load(Ordering::Acquire) != 0 {
            drop(lock);
            meanwhile();
            lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::Arc, thread, vec, vec::Vec};

    // One test: the count is the process's own.
    #[test]
    fn the_queue_waits_for_the_work_in_order_and_after_a_panic() {
        wait();
        let done = Arc::new(Mutex::new(Vec::new()));
        let (first, second) = (Behind::new(), Behind::new());
        let log = done.clone();
        let worker = thread::spawn(move || {
            for (n, work) in [(1, first), (2, second)] {
                work.run(|| {
                    // its own calls into the queue do not wait for itself
                    wait();
                    thread::sleep(Duration::from_millis(20));
                    log.lock().unwrap().push(n);
                });
            }
        });
        wait();
        done.lock().unwrap().push(3);
        worker.join().unwrap();
        assert_eq!(*done.lock().unwrap(), vec![1, 2, 3]);

        let work = Behind::new();
        let worker = thread::spawn(move || work.run(|| panic!("the work fails")));
        wait();
        assert!(worker.join().is_err());
        assert!(!OWN.get());

        // work that needs the waiting thread to answer it first
        static ANSWERED: AtomicUsize = AtomicUsize::new(0);
        meanwhile(|| {
            ANSWERED.fetch_add(1, Ordering::Relaxed);
        });
        let work = Behind::new();
        let worker = thread::spawn(move || {
            work.run(|| {
                while ANSWERED.load(Ordering::Relaxed) == 0 {
                    thread::yield_now();
                }
            })
        });
        wait();
        worker.join().unwrap();

        // work dropped without being done frees the queue too
        drop(Behind::new());
        wait();
    }
}
