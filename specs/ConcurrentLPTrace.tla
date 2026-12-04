------------------------- MODULE ConcurrentLPTrace -------------------------
\* Trace-conformance TLA+ specification for real multi-threaded runs of
\* `solve_concurrent` (src/solve.rs), checked via:
\* `everystate conform -hidden 1 -trace <file> specs/ConcurrentLPTrace.tla`.

EXTENDS Naturals, FiniteSets

CONSTANTS
    Racers

VARIABLES
    sent,           \* Subset of Racers that have sent a result
    received_cnt,   \* Number of racer results processed by coordinator
    flag,           \* Shared AtomicBool cancellation flag
    has_first,      \* TRUE once a conclusive winner is recorded
    has_stopped     \* TRUE once a non-conclusive Stopped fallback is recorded

vars == <<sent, received_cnt, flag, has_first, has_stopped>>

TypeOK ==
    /\ sent \subseteq Racers
    /\ received_cnt \in 0..Cardinality(Racers)
    /\ flag \in BOOLEAN
    /\ has_first \in BOOLEAN
    /\ has_stopped \in BOOLEAN

Init ==
    /\ sent = {}
    /\ received_cnt = 0
    /\ flag = FALSE
    /\ has_first = FALSE
    /\ has_stopped = FALSE

\* Unlogged racer completion before coordinator receives `r`
RacerSend(r) ==
    /\ r \in Racers
    /\ r \notin sent
    /\ sent' = sent \cup {r}
    /\ UNCHANGED <<received_cnt, flag, has_first, has_stopped>>

\* Logged coordinator receive step for racer `r`
CoordReceive(r) ==
    /\ r \in sent
    /\ received_cnt < Cardinality(Racers)
    /\ received_cnt' = received_cnt + 1
    /\ \/ \* Case 1: first conclusive winner sets `flag` and `has_first`
          /\ ~has_first
          /\ flag' = TRUE
          /\ has_first' = TRUE
          /\ has_stopped' = has_stopped
       \/ \* Case 2: non-cancelled stopped fallback (`Limit::Iterations`)
          /\ ~has_stopped
          /\ flag' = flag
          /\ has_first' = has_first
          /\ has_stopped' = TRUE
       \/ \* Case 3: subsequent/cancelled/error message leaves winner state intact
          /\ flag' = flag
          /\ has_first' = has_first
          /\ has_stopped' = has_stopped
    /\ UNCHANGED <<sent>>

Next ==
    \/ \E r \in Racers : RacerSend(r)
    \/ \E r \in Racers : CoordReceive(r)

Spec == Init /\ [][Next]_vars

\* ---- Safety Invariants ----

FlagMatchesWinner ==
    flag <=> has_first

ReceivedBoundedBySent ==
    received_cnt <= Cardinality(sent)

=============================================================================
