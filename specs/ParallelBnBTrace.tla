------------------------- MODULE ParallelBnBTrace -------------------------
\* Trace-conformance TLA+ specification for real multi-threaded runs of
\* feasible's parallel Branch-and-Bound worker pool (src/mip/search.rs).
\*
\* Unlike ParallelBnB.tla (which fixes a 7-node tree for exhaustive model
\* checking), this spec abstracts the tree topology to `pool_size` so any
\* real MIP solve trace recorded under `Shared.pool`'s mutex can be checked
\* with `everystate conform -hidden 1 -trace <file> specs/ParallelBnBTrace.tla`.

EXTENDS Naturals, FiniteSets

CONSTANTS
    Workers     \* Set of worker IDs, e.g. {0, 1, 2, 3}

VARIABLES
    pool_size,  \* Number of open nodes in Shared.pool
    active,     \* Shared.pool.active
    done,       \* Shared.pool.done
    stopping,   \* Shared.stopping
    wstate      \* [Workers -> {"idle", "waiting", "processing", "exited"}]

vars == <<pool_size, active, done, stopping, wstate>>

TypeOK ==
    /\ pool_size \in Nat
    /\ active \in 0..Cardinality(Workers)
    /\ done \in BOOLEAN
    /\ stopping \in BOOLEAN
    /\ wstate \in [Workers -> {"idle", "waiting", "processing", "exited"}]

Init ==
    /\ pool_size = 1
    /\ active = 0
    /\ done = FALSE
    /\ stopping = FALSE
    /\ wstate = [w \in Workers |-> "idle"]

\* Worker `w` pops one node from `pool` (possibly pruning >= 0 nodes first)
AcquirePop(w) ==
    /\ wstate[w] = "idle"
    /\ ~done
    /\ ~stopping
    /\ pool_size > 0
    /\ \E rem \in 0..(pool_size - 1) : pool_size' = rem
    /\ active' = active + 1
    /\ wstate' = [wstate EXCEPT ![w] = "processing"]
    /\ UNCHANGED <<done, stopping>>

\* Worker `w` finds no unpruned nodes while other workers are active -> waits
AcquireWait(w) ==
    /\ wstate[w] = "idle"
    /\ ~done
    /\ ~stopping
    /\ active > 0
    /\ pool_size' = 0
    /\ wstate' = [wstate EXCEPT ![w] = "waiting"]
    /\ UNCHANGED <<active, done, stopping>>

\* Waiting worker wakes up to re-check pool
Wakeup(w) ==
    /\ wstate[w] = "waiting"
    /\ wstate' = [wstate EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<pool_size, active, done, stopping>>

\* Worker `w` finds no unpruned nodes and active = 0 -> marks done & exits
AcquireFinish(w) ==
    /\ wstate[w] = "idle"
    /\ ~done
    /\ ~stopping
    /\ active = 0
    /\ pool_size' = 0
    /\ done' = TRUE
    /\ wstate' = [wstate EXCEPT ![w] = "exited"]
    /\ UNCHANGED <<active, stopping>>

\* Worker `w` exits on `done` or `stopping`
AcquireExit(w) ==
    /\ wstate[w] = "idle"
    /\ (done \/ stopping)
    /\ wstate' = [wstate EXCEPT ![w] = "exited"]
    /\ UNCHANGED <<pool_size, active, done, stopping>>

\* Worker `w` pushes a child (or re-pushes its node on limit/restart) into `pool`
Push(w) ==
    /\ wstate[w] = "processing"
    /\ pool_size' = pool_size + 1
    /\ UNCHANGED <<active, done, stopping, wstate>>

\* Worker `w` releases its active slot (optionally giving back a node) and stays idle
ReleaseIdle(w) ==
    /\ wstate[w] = "processing"
    /\ active > 0
    /\ \E np \in {pool_size, pool_size + 1} :
        /\ pool_size' = np
        /\ active' = active - 1
        /\ done' = (done \/ (active' = 0 /\ np = 0))
    /\ wstate' = [wstate EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<stopping>>

\* Worker `w` releases its active slot and exits (on stopping or error)
ReleaseExit(w) ==
    /\ wstate[w] = "processing"
    /\ active > 0
    /\ \E np \in {pool_size, pool_size + 1} :
        /\ pool_size' = np
        /\ active' = active - 1
        /\ done' = (done \/ (active' = 0 /\ np = 0))
    /\ wstate' = [wstate EXCEPT ![w] = "exited"]
    /\ UNCHANGED <<stopping>>

\* Unlogged transition: any thread sets `Shared.stopping = TRUE`
SetStopping ==
    /\ ~stopping
    /\ stopping' = TRUE
    /\ UNCHANGED <<pool_size, active, done, wstate>>

Next ==
    \/ SetStopping
    \/ \E w \in Workers :
        \/ AcquirePop(w)
        \/ AcquireWait(w)
        \/ Wakeup(w)
        \/ AcquireFinish(w)
        \/ AcquireExit(w)
        \/ Push(w)
        \/ ReleaseIdle(w)
        \/ ReleaseExit(w)

Spec == Init /\ [][Next]_vars

\* ---- Safety Invariants checked on every step of the recorded trace ----

ActiveMatchesWorkers ==
    active = Cardinality({w \in Workers : wstate[w] = "processing"})

NoPrematureDone ==
    done => (active = 0 /\ pool_size = 0)

=============================================================================
