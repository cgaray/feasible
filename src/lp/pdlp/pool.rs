//! Fork–join worker pool for the data-parallel PDHG kernels (std threads
//! only). Workers live for the duration of one solve inside a
//! `std::thread::scope`; every [`Pool::run`] call executes a borrowed job
//! once per thread index and returns when all of them have finished.

use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Workers spin this long for the next job before parking.
const SPIN: Duration = Duration::from_micros(300);

type Job = *const (dyn Fn(usize) + Sync + 'static);

#[repr(align(64))]
struct CachePadded<T>(T);

struct Shared {
    epoch: AtomicU64,
    quit: AtomicBool,
    panicked: AtomicBool,
    job: UnsafeCell<Option<Job>>,
    done: CachePadded<AtomicUsize>,
    parked: CachePadded<AtomicUsize>,
}

// The job slot is written by the owner only while all workers are idle and
// read by the workers only after observing a new epoch (release/acquire).
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    fn new() -> Shared {
        Shared {
            epoch: AtomicU64::new(0),
            quit: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            done: CachePadded(AtomicUsize::new(0)),
            parked: CachePadded(AtomicUsize::new(0)),
        }
    }
}

pub(crate) struct Pool<'s> {
    shared: &'s Shared,
    workers: Vec<std::thread::Thread>,
}

impl<'s> Pool<'s> {
    /// Run `f` with a scoped pool of `threads` participants (the caller plus
    /// `threads - 1` workers). Encapsulating `Shared` inside `with_scope`
    /// guarantees a 1-to-1 ownership between `Pool` and its `Shared` state.
    pub(crate) fn with_scope<R>(threads: usize, f: impl FnOnce(&mut Pool<'_>) -> R) -> R {
        let shared = Shared::new();
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for t in 1..threads.max(1) {
                let sh = &shared;
                let h = std::thread::Builder::new().name(format!("feasible-pdlp-{t}")).spawn_scoped(scope, move || worker(sh, t));
                match h {
                    Ok(h) => workers.push(h.thread().clone()),
                    Err(_) => break,
                }
            }
            let mut pool = Pool { shared: &shared, workers };
            f(&mut pool)
        })
    }

    /// Number of participants (including the calling thread).
    pub(crate) fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Run `f(t)` for every `t in 0..threads()`; `f(0)` runs on this thread.
    pub(crate) fn run(&mut self, f: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() {
            f(0);
            return;
        }
        let sh = self.shared;
        // SAFETY: the lifetime is erased only until this call returns; we
        // wait (also when `f(0)` panics) until every worker has finished.
        let ptr: Job = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(f) };
        unsafe { *sh.job.get() = Some(ptr) };
        sh.done.0.store(0, Ordering::Relaxed);
        sh.epoch.fetch_add(1, Ordering::SeqCst);
        if sh.parked.0.load(Ordering::SeqCst) > 0 {
            for w in &self.workers {
                w.unpark();
            }
        }
        struct Wait<'a>(&'a Shared, usize);
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                let mut spins = 0u32;
                while self.0.done.0.load(Ordering::Acquire) < self.1 {
                    spins += 1;
                    if spins < 1 << 14 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                unsafe { *self.0.job.get() = None };
            }
        }
        let wait = Wait(sh, self.workers.len());
        f(0);
        drop(wait);
        if sh.panicked.swap(false, Ordering::Relaxed) {
            panic!("pdlp worker panicked");
        }
    }
}

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        for w in &self.workers {
            w.unpark();
        }
    }
}

fn worker(sh: &Shared, t: usize) {
    let mut seen = 0u64;
    loop {
        let mut e = sh.epoch.load(Ordering::Acquire);
        if e == seen {
            let mut n = 0u32;
            let mut t0: Option<Instant> = None;
            loop {
                e = sh.epoch.load(Ordering::Acquire);
                if e != seen {
                    break;
                }
                n += 1;
                if n.is_multiple_of(64) {
                    let start = *t0.get_or_insert_with(Instant::now);
                    if start.elapsed() > SPIN {
                        sh.parked.0.fetch_add(1, Ordering::SeqCst);
                        e = sh.epoch.load(Ordering::SeqCst);
                        if e != seen {
                            sh.parked.0.fetch_sub(1, Ordering::Relaxed);
                            break;
                        }
                        std::thread::park_timeout(Duration::from_millis(5));
                        sh.parked.0.fetch_sub(1, Ordering::Relaxed);
                    }
                } else {
                    std::hint::spin_loop();
                }
            }
        }
        seen = e;
        if sh.quit.load(Ordering::Acquire) {
            return;
        }
        let job = unsafe { (*sh.job.get()).expect("job") };
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job)(t) })).is_ok();
        if !ok {
            sh.panicked.store(true, Ordering::Relaxed);
        }
        sh.done.0.fetch_add(1, Ordering::Release);
    }
}

/// Raw pointer to a buffer whose disjoint ranges are written by different
/// threads.
#[derive(Clone, Copy)]
pub(crate) struct SyncPtr<'a> {
    ptr: *mut f64,
    len: usize,
    _marker: PhantomData<&'a mut [f64]>,
}
unsafe impl Sync for SyncPtr<'_> {}
unsafe impl Send for SyncPtr<'_> {}

impl<'a> SyncPtr<'a> {
    pub(crate) fn new(v: &'a mut [f64]) -> SyncPtr<'a> {
        SyncPtr { ptr: v.as_mut_ptr(), len: v.len(), _marker: PhantomData }
    }

    /// The sub-slice `a..b`.
    ///
    /// # Safety
    /// `a <= b <= self.len`, the backing slice must outlive the returned
    /// reference, and `a..b` must not alias any concurrent read or write.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice(&self, a: usize, b: usize) -> &mut [f64] {
        debug_assert!(a <= b && b <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(a), b - a) }
    }
}

/// Split `0..len` into `parts` contiguous ranges of roughly equal weight,
/// where item `i` weighs `start[i+1] - start[i] + 1` (CSR/CSC pointers).
pub(crate) fn balanced_split(start: &[usize], parts: usize) -> Vec<usize> {
    let len = start.len() - 1;
    let total = start[len] + len;
    let mut cuts = vec![0usize];
    let mut i = 0;
    for p in 1..parts {
        let target = total * p / parts;
        while i < len && start[i] + i < target {
            i += 1;
        }
        cuts.push(i.max(*cuts.last().unwrap()));
    }
    cuts.push(len);
    cuts
}
