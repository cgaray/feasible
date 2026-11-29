---------------------------- MODULE ParallelBnB ----------------------------
\* Formal TLA+ specification of feasible's parallel Branch-and-Bound worker
\* coordination protocol (src/mip/mod.rs, src/mip/search.rs, src/mip/learn.rs).
\*
\* Models:
\* - Shared node pool (`Pool`), `active` worker count, `done` flag
\* - Incumbent `z_inc` (monotone best objective)
\* - Plunging (keeping one child locally across iterations) vs returning to pool
\* - Time/node limit stops (`stopping`, `stop`)
\* - Root/periodic restart (`restart`) with node re-push
\* - Early error abort (`early`)
\*
\* Verified properties:
\* - Safety: ActiveMatchesWorkers, NoPrematureDone, NoLostOptimum,
\*           ValidDualBoundOnStop, ExactOptimumOnDone
\* - Liveness: EventuallyTerminates (no deadlock / livelock)

EXTENDS Naturals, FiniteSets

CONSTANTS
    Workers,        \* Set of worker IDs, e.g. {1, 2, 3}
    AllowStop,      \* Boolean: allow nondeterministic time/node limits
    AllowRestart,   \* Boolean: allow nondeterministic restarts
    AllowError      \* Boolean: allow nondeterministic unrecoverable LP errors

\* Concrete finite B&B tree (7 nodes: root 1, internal 2..3, leaves 4..7):
\*            1 (lb=2)
\*          /          \
\*      2 (lb=3)      3 (lb=4)
\*      /    \         /    \
\*  4(inf) 5(sol=6) 6(sol=5) 7(lb=7,inf)
\*
\* True global optimum OPT = 5 (at leaf 6, ancestor path {1, 3, 6}).
\* Note: leaf 5 has a suboptimal incumbent (6) that must NOT prune node 3 (lb=4)
\* or leaf 6 (lb=5, sol=5), while leaf 6 (sol=5) DOES prune any node with lb >= 5.

Nodes == 1..7
INF == 99
OPT == 5
NONE == 0

IsLeaf(n) == n \in 4..7

LeftChild(n)  == IF n = 1 THEN 2 ELSE IF n = 2 THEN 4 ELSE 6
RightChild(n) == IF n = 1 THEN 3 ELSE IF n = 2 THEN 5 ELSE 7

Bound(n) ==
    CASE n = 1 -> 2
      [] n = 2 -> 3
      [] n = 3 -> 4
      [] n = 4 -> 3
      [] n = 5 -> 6
      [] n = 6 -> 5
      [] n = 7 -> 7

\* Sol(n) = INF means infeasible leaf (pruned by LP); finite means integer-feasible
Sol(n) ==
    CASE n = 5 -> 6
      [] n = 6 -> 5
      [] OTHER -> INF

\* Nodes on the path to the unique optimal leaf 6
OptAncestors == {1, 3, 6}

MinSet(S) ==
    IF S = {} THEN INF
    ELSE CHOOSE x \in S : \A y \in S : x <= y

Min2(a, b) == IF a <= b THEN a ELSE b

VARIABLES
    pool,       \* Subset of Nodes currently in Shared.pool
    active,     \* Shared.pool.active: count of workers holding a node
    done,       \* Shared.pool.done
    stopping,   \* Shared.stopping
    stop,       \* Shared.stop: "none" | "time" | "nodes"
    restart,    \* Shared.restart
    early,      \* Shared.early: "none" | "err"
    z_inc,      \* Shared.z_inc (INF if no incumbent yet)
    wstate,     \* [Workers -> {"idle", "waiting", "processing", "plunging", "exited"}]
    wnode       \* [Workers -> Nodes \cup {NONE}]

vars == <<pool, active, done, stopping, stop, restart, early, z_inc, wstate, wnode>>

TypeOK ==
    /\ pool \subseteq Nodes
    /\ active \in 0..Cardinality(Workers)
    /\ done \in BOOLEAN
    /\ stopping \in BOOLEAN
    /\ stop \in {"none", "time", "nodes"}
    /\ restart \in BOOLEAN
    /\ early \in {"none", "err"}
    /\ z_inc \in {5, 6, INF}
    /\ wstate \in [Workers -> {"idle", "waiting", "processing", "plunging", "exited"}]
    /\ wnode \in [Workers -> Nodes \cup {NONE}]

Init ==
    /\ pool = {1}
    /\ active = 0
    /\ done = FALSE
    /\ stopping = FALSE
    /\ stop = "none"
    /\ restart = FALSE
    /\ early = "none"
    /\ z_inc = INF
    /\ wstate = [w \in Workers |-> "idle"]
    /\ wnode = [w \in Workers |-> NONE]

\* Helper: release(give_back) in src/mip/search.rs:751-762
Release(w, giveBack, nextState) ==
    LET newPool == IF giveBack = NONE THEN pool ELSE pool \cup {giveBack}
        newActive == active - 1
    IN
    /\ pool' = newPool
    /\ active' = newActive
    /\ done' = (done \/ (newActive = 0 /\ newPool = {}))
    /\ wstate' = [wstate EXCEPT ![w] = nextState]
    /\ wnode' = [wnode EXCEPT ![w] = NONE]

\* Worker `w` in "idle" acquires a node from `pool` (pruning nodes with Bound >= z_inc)
\* Mirrors Worker::acquire (src/mip/search.rs:720-748)
AcquirePop(w) ==
    /\ wstate[w] = "idle"
    /\ ~done
    /\ ~stopping
    /\ LET live == {n \in pool : Bound(n) < z_inc}
       IN
       /\ live /= {}
       /\ \E n \in live :
            /\ pool' = live \ {n}
            /\ active' = active + 1
            /\ wstate' = [wstate EXCEPT ![w] = "processing"]
            /\ wnode' = [wnode EXCEPT ![w] = n]
    /\ UNCHANGED <<done, stopping, stop, restart, early, z_inc>>

\* Worker `w` sees no unpruned nodes in `pool`, active > 0 -> waits on condvar
AcquireWait(w) ==
    /\ wstate[w] = "idle"
    /\ ~done
    /\ ~stopping
    /\ {n \in pool : Bound(n) < z_inc} = {}
    /\ active > 0
    /\ pool' = {}
    /\ wstate' = [wstate EXCEPT ![w] = "waiting"]
    /\ UNCHANGED <<active, done, stopping, stop, restart, early, z_inc, wnode>>

\* Worker `w` sees no unpruned nodes in `pool` and active = 0 -> marks done & exits
AcquireFinish(w) ==
    /\ wstate[w] = "idle"
    /\ ~done
    /\ ~stopping
    /\ {n \in pool : Bound(n) < z_inc} = {}
    /\ active = 0
    /\ pool' = {}
    /\ done' = TRUE
    /\ wstate' = [wstate EXCEPT ![w] = "exited"]
    /\ UNCHANGED <<active, stopping, stop, restart, early, z_inc, wnode>>

\* Worker `w` sees done or stopping -> exits
AcquireExit(w) ==
    /\ wstate[w] = "idle"
    /\ (done \/ stopping)
    /\ wstate' = [wstate EXCEPT ![w] = "exited"]
    /\ UNCHANGED <<pool, active, done, stopping, stop, restart, early, z_inc, wnode>>

\* Waiting worker wakes up (via notify_all/notify_one or 5ms wait_timeout)
Wakeup(w) ==
    /\ wstate[w] = "waiting"
    /\ wstate' = [wstate EXCEPT ![w] = "idle"]
    /\ UNCHANGED <<pool, active, done, stopping, stop, restart, early, z_inc, wnode>>

\* Worker `w` processes a node that is pruned by bound or infeasible leaf
ProcessPrune(w) ==
    /\ wstate[w] = "processing"
    /\ LET n == wnode[w] IN
       /\ (Bound(n) >= z_inc \/ (IsLeaf(n) /\ Sol(n) = INF))
       /\ Release(w, NONE, "idle")
    /\ UNCHANGED <<stopping, stop, restart, early, z_inc>>

\* Worker `w` processes an integer-feasible leaf -> try_incumbent + release(None)
ProcessIncumbent(w) ==
    /\ wstate[w] = "processing"
    /\ LET n == wnode[w] IN
       /\ Bound(n) < z_inc
       /\ IsLeaf(n)
       /\ Sol(n) < INF
       /\ z_inc' = Min2(z_inc, Sol(n))
       /\ Release(w, NONE, "idle")
    /\ UNCHANGED <<stopping, stop, restart, early>>

\* Worker `w` branches on internal node `n`: pushes RightChild, plunges into LeftChild
ProcessBranchPlunge(w) ==
    /\ wstate[w] = "processing"
    /\ LET n == wnode[w] IN
       /\ Bound(n) < z_inc
       /\ ~IsLeaf(n)
       /\ pool' = pool \cup {RightChild(n)}
       /\ wstate' = [wstate EXCEPT ![w] = "plunging"]
       /\ wnode' = [wnode EXCEPT ![w] = LeftChild(n)]
    /\ UNCHANGED <<active, done, stopping, stop, restart, early, z_inc>>

\* Worker `w` branches and returns both children to pool (BestBound / hybrid plunge cap)
ProcessBranchPool(w) ==
    /\ wstate[w] = "processing"
    /\ LET n == wnode[w] IN
       /\ Bound(n) < z_inc
       /\ ~IsLeaf(n)
       /\ LET newPool == pool \cup {LeftChild(n), RightChild(n)}
              newActive == active - 1
          IN
          /\ pool' = newPool
          /\ active' = newActive
          /\ done' = (done \/ (newActive = 0 /\ newPool = {}))
          /\ wstate' = [wstate EXCEPT ![w] = "idle"]
          /\ wnode' = [wnode EXCEPT ![w] = NONE]
    /\ UNCHANGED <<stopping, stop, restart, early, z_inc>>

\* Plunging worker continues to process its local child if not stopping
PlungeContinue(w) ==
    /\ wstate[w] = "plunging"
    /\ ~stopping
    /\ wstate' = [wstate EXCEPT ![w] = "processing"]
    /\ UNCHANGED <<pool, active, done, stopping, stop, restart, early, z_inc, wnode>>

\* Plunging worker sees stopping -> release(Some(child)) & exit (src/mip/search.rs:783-787)
PlungeStop(w) ==
    /\ wstate[w] = "plunging"
    /\ stopping
    /\ Release(w, wnode[w], "exited")
    /\ UNCHANGED <<stopping, stop, restart, early, z_inc>>

\* Worker hits TimeLimit or NodeLimit inside process(): pushes node back, sets stop, releases
\* Mirrors src/mip/search.rs:836-840, 978-986
ProcessTimeout(w) ==
    /\ AllowStop
    /\ wstate[w] = "processing"
    /\ ~stopping
    /\ LET n == wnode[w] IN
       /\ Release(w, n, "idle")
       /\ stopping' = TRUE
       /\ stop' = IF stop = "none" THEN "time" ELSE stop
    /\ UNCHANGED <<restart, early, z_inc>>

\* Worker triggers root/periodic restart: pushes node back, sets restart + stop, releases
\* Mirrors src/mip/search.rs:1115-1118
ProcessRestart(w) ==
    /\ AllowRestart
    /\ wstate[w] = "processing"
    /\ ~stopping
    /\ LET n == wnode[w] IN
       /\ Bound(n) < z_inc
       /\ ~IsLeaf(n)
       /\ Release(w, n, "idle")
       /\ restart' = TRUE
       /\ stopping' = TRUE
       /\ stop' = IF stop = "none" THEN "nodes" ELSE stop
    /\ UNCHANGED <<early, z_inc>>

\* Worker hits unrecoverable LP error: sets early = "err", stopping = TRUE, releases, exits
\* Mirrors src/mip/search.rs:821-825
ProcessError(w) ==
    /\ AllowError
    /\ wstate[w] = "processing"
    /\ early' = IF early = "none" THEN "err" ELSE early
    /\ stopping' = TRUE
    /\ Release(w, NONE, "exited")
    /\ UNCHANGED <<stop, restart, z_inc>>

\* Idle worker sees deadline before acquiring (src/mip/search.rs:789-792)
IdleTimeout(w) ==
    /\ AllowStop
    /\ wstate[w] = "idle"
    /\ ~done
    /\ ~stopping
    /\ stopping' = TRUE
    /\ stop' = IF stop = "none" THEN "time" ELSE stop
    /\ UNCHANGED <<pool, active, done, restart, early, z_inc, wstate, wnode>>

WorkerStep(w) ==
    \/ AcquirePop(w)
    \/ AcquireWait(w)
    \/ AcquireFinish(w)
    \/ AcquireExit(w)
    \/ Wakeup(w)
    \/ ProcessPrune(w)
    \/ ProcessIncumbent(w)
    \/ ProcessBranchPlunge(w)
    \/ ProcessBranchPool(w)
    \/ PlungeContinue(w)
    \/ PlungeStop(w)
    \/ ProcessTimeout(w)
    \/ ProcessRestart(w)
    \/ ProcessError(w)
    \/ IdleTimeout(w)

AllExited == \A w \in Workers : wstate[w] = "exited"

Terminated == AllExited /\ UNCHANGED vars

Next ==
    \/ (\E w \in Workers : WorkerStep(w))
    \/ Terminated

\* Per-worker weak fairness (every runnable worker thread is eventually scheduled)
Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ \A w \in Workers : WF_vars(WorkerStep(w))

\* ---- Safety Invariants ----

\* 1. `active` always equals the exact number of workers holding a node
ActiveMatchesWorkers ==
    active = Cardinality({w \in Workers : wstate[w] \in {"processing", "plunging"}})

\* 2. `done` is never set while work remains
NoPrematureDone ==
    done => (active = 0 /\ pool = {})

\* 3. If no error occurred and the optimum has not yet been found, an ancestor
\*    of the optimal leaf is ALWAYS either in `pool` or held by an active worker
HeldNodes ==
    {wnode[w] : w \in {u \in Workers : wstate[u] \in {"processing", "plunging"}}}

NoLostOptimum ==
    (early = "none" /\ z_inc > OPT) => ((pool \cup HeldNodes) \cap OptAncestors /= {})

\* 4. When all workers exit on a limit/restart (without error), `pool.min_bound().min(z_inc)`
\*    is a valid lower bound on OPT (src/mip/mod.rs:1019, 1118)
ValidDualBoundOnStop ==
    (AllExited /\ early = "none" /\ stop /= "none") =>
        Min2(MinSet({Bound(n) : n \in pool}), z_inc) <= OPT

\* 5. When all workers exit normally (no stop, no error, no restart), z_inc = OPT
ExactOptimumOnDone ==
    (AllExited /\ early = "none" /\ stop = "none" /\ ~restart) =>
        z_inc = OPT

\* ---- Liveness ----

\* Every worker eventually exits (no deadlock or livelock)
EventuallyTerminates == <>AllExited

=============================================================================
