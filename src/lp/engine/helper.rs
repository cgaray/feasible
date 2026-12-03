//! Persistent spin-then-park helper thread pool for concurrent simplex work.

use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const IDLE: u32 = 0;
const READY: u32 = 1;
const DONE: u32 = 2;
const QUIT: u32 = 3;

type Job = *mut (dyn FnMut() + Send + 'static);

struct Shared {
    state: AtomicU32,
    panicked: AtomicBool,
    job: UnsafeCell<Option<Job>>,
}
// The job slot is written only by the owner while the worker is idle and
// read only by the worker after it observed READY (release/acquire).
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

struct Worker {
    shared: Arc<Shared>,
    handle: Option<JoinHandle<()>>,
}

pub(crate) struct Pool {
    workers: Vec<Worker>,
}

impl Pool {
    /// Up to `n` helper threads (fewer if spawning fails); None if none.
    pub(crate) fn new(n: usize) -> Option<Pool> {
        let mut workers = Vec::new();
        for i in 0..n {
            let shared =
                Arc::new(Shared { state: AtomicU32::new(IDLE), panicked: AtomicBool::new(false), job: UnsafeCell::new(None) });
            let sh = shared.clone();
            match std::thread::Builder::new().name(format!("feasible-helper-{i}")).spawn(move || worker(&sh)) {
                Ok(h) => workers.push(Worker { shared, handle: Some(h) }),
                Err(_) => break,
            }
        }
        (!workers.is_empty()).then_some(Pool { workers })
    }

    pub(crate) fn size(&self) -> usize {
        self.workers.len()
    }

    /// Run `jobs[i]` on helper `i` (at most `size()` jobs) and `main` on
    /// this thread; returns once all are finished.
    pub(crate) fn join<R>(&mut self, jobs: &mut [&mut (dyn FnMut() + Send)], main: impl FnOnce() -> R) -> R {
        assert!(jobs.len() <= self.workers.len());
        struct Wait<'s>(&'s [Worker], usize);
        impl<'s> Wait<'s> {
            fn dispatch(&mut self, job: &mut (dyn FnMut() + Send)) {
                let w = &self.0[self.1];
                let sh = &*w.shared;
                debug_assert_eq!(sh.state.load(Ordering::Relaxed), IDLE);
                // SAFETY: the lifetime is erased only for the duration of
                // `Pool::join`: `Wait` blocks (also during unwinding) until
                // every dispatched worker has finished with its job.
                let ptr: Job = unsafe { std::mem::transmute::<*mut (dyn FnMut() + Send + '_), Job>(job) };
                unsafe { *sh.job.get() = Some(ptr) };
                sh.state.store(READY, Ordering::Release);
                if let Some(h) = &w.handle {
                    h.thread().unpark();
                }
                self.1 += 1;
            }
        }
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                for w in &self.0[..self.1] {
                    let sh = &*w.shared;
                    let mut spins = 0u32;
                    while sh.state.load(Ordering::Acquire) != DONE {
                        spins += 1;
                        if spins < 1 << 16 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                    }
                    unsafe { *sh.job.get() = None };
                    sh.state.store(IDLE, Ordering::Relaxed);
                }
            }
        }
        let mut wait = Wait(&self.workers, 0);
        for job in jobs.iter_mut() {
            wait.dispatch(&mut **job);
        }
        let r = main();
        drop(wait);
        for w in &self.workers {
            if w.shared.panicked.swap(false, Ordering::Relaxed) {
                panic!("helper thread job panicked");
            }
        }
        r
    }
}

fn worker(sh: &Shared) {
    loop {
        let t0 = Instant::now();
        let mut n = 0u32;
        loop {
            match sh.state.load(Ordering::Acquire) {
                READY => break,
                QUIT => return,
                _ => {}
            }
            n += 1;
            if n.is_multiple_of(64) && t0.elapsed() > Duration::from_micros(super::HELPER_SPIN_US) {
                std::thread::park_timeout(Duration::from_millis(20));
            } else {
                std::hint::spin_loop();
            }
        }
        let job = unsafe { (*sh.job.get()).unwrap() };
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job)() })).is_ok();
        if !ok {
            sh.panicked.store(true, Ordering::Relaxed);
        }
        sh.state.store(DONE, Ordering::Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for w in &mut self.workers {
            w.shared.state.store(QUIT, Ordering::Release);
            if let Some(h) = w.handle.take() {
                h.thread().unpark();
                let _ = h.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Pool;

    #[test]
    fn helper_pool_join_and_panic() {
        let mut pool = Pool::new(2).expect("spawn helper threads");
        assert_eq!(pool.size(), 2);
        let mut a = 0usize;
        let mut b = 0usize;
        let res = pool.join(
            &mut [
                &mut || {
                    a = 10;
                },
                &mut || {
                    b = 20;
                },
            ],
            || 30usize,
        );
        assert_eq!((a, b, res), (10, 20, 30));

        // Panic in a helper propagates and leaves the pool usable.
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.join(&mut [&mut || panic!("boom")], || {});
        }));
        assert!(caught.is_err());

        let mut c = 0usize;
        pool.join(&mut [&mut || c = 42], || {});
        assert_eq!(c, 42);
    }
}
