---------------------------- MODULE ConcurrentLP ----------------------------
\* Formal TLA+ specification of feasible's concurrent LP race protocol
\* (solve_concurrent in src/solve.rs:392-445).
\*
\* Models `k` parallel LP variants racing via an mpsc channel and a shared
\* AtomicBool `flag` interrupt. The coordinator picks the first non-interrupted
\* Ok outcome as `first`, sets `flag = TRUE`, and falls back to `fallback` if
\* all racers fail.

EXTENDS Naturals, FiniteSets

CONSTANTS
    Racers          \* Set of racer IDs, e.g. {1, 2, 3}

Outcomes == {"Optimal", "TimeLimit", "Err"}

VARIABLES
    rstate,         \* [Racers -> {"running", "sent"}]
    chan,           \* Set of <<racer, outcome, was_interrupted>> messages in flight
    flag,           \* Shared AtomicBool interrupt flag
    received,       \* Set of racers whose messages have been processed
    first,          \* "none" | "Optimal" | "TimeLimit" | "Interrupted" | "Err"
    fallback,       \* "none" | "Optimal" | "TimeLimit" | "Interrupted" | "Err"
    hadOkRacer      \* Ghost variable: TRUE if any racer finished with non-interrupted Ok

vars == <<rstate, chan, flag, received, first, fallback, hadOkRacer>>

TypeOK ==
    /\ rstate \in [Racers -> {"running", "sent"}]
    /\ flag \in BOOLEAN
    /\ received \subseteq Racers
    /\ first \in {"none", "Optimal", "TimeLimit", "Interrupted", "Err"}
    /\ fallback \in {"none", "Optimal", "TimeLimit", "Interrupted", "Err"}
    /\ hadOkRacer \in BOOLEAN

Init ==
    /\ rstate = [r \in Racers |-> "running"]
    /\ chan = {}
    /\ flag = FALSE
    /\ received = {}
    /\ first = "none"
    /\ fallback = "none"
    /\ hadOkRacer = FALSE

\* Racer `r` finishes with Optimal or real TimeLimit or Err
RacerFinish(r, out) ==
    /\ rstate[r] = "running"
    /\ out \in Outcomes
    /\ rstate' = [rstate EXCEPT ![r] = "sent"]
    /\ chan' = chan \cup {<<r, out>>}
    /\ hadOkRacer' = (hadOkRacer \/ out \in {"Optimal", "TimeLimit"})
    /\ UNCHANGED <<flag, received, first, fallback>>

\* Racer `r` observes flag = TRUE and stops early with TimeLimit (interrupted)
RacerInterrupted(r) ==
    /\ rstate[r] = "running"
    /\ flag = TRUE
    /\ rstate' = [rstate EXCEPT ![r] = "sent"]
    /\ chan' = chan \cup {<<r, "Interrupted">>}
    /\ UNCHANGED <<flag, received, first, fallback, hadOkRacer>>

\* Coordinator receives a message from `chan` (src/solve.rs:434-442)
\* Note: In Rust, both real TimeLimit and Interrupted return Ok(Stopped { Time }),
\* distinguished by `flag.load(SeqCst)` at receive time.
CoordReceive ==
    /\ \E msg \in chan :
        LET r == msg[1]
            out == msg[2]
            isOk == out \in {"Optimal", "TimeLimit", "Interrupted"}
            interrupted == (out \in {"TimeLimit", "Interrupted"}) /\ flag
        IN
        /\ chan' = chan \ {msg}
        /\ received' = received \cup {r}
        /\ IF first = "none" /\ ~interrupted /\ isOk THEN
               /\ flag' = TRUE
               /\ first' = out
               /\ fallback' = fallback
           ELSE IF fallback = "none" THEN
               /\ flag' = flag
               /\ first' = first
               /\ fallback' = out
           ELSE
               /\ flag' = flag
               /\ first' = first
               /\ fallback' = fallback
    /\ UNCHANGED <<rstate, hadOkRacer>>

Done == received = Racers
Result == IF first /= "none" THEN first ELSE fallback

Terminated == Done /\ UNCHANGED vars

Next ==
    \/ (\E r \in Racers : (\E out \in Outcomes : RacerFinish(r, out)) \/ RacerInterrupted(r))
    \/ CoordReceive
    \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* ---- Safety Invariants ----

\* 1. Coordinator always produces a result once all racers finish
AlwaysHasResult == Done => Result /= "none"

\* 2. If any racer produced a real Ok outcome, coordinator never returns Err or Interrupted
NeverDropsWinner ==
    (Done /\ hadOkRacer) => Result \in {"Optimal", "TimeLimit"}

\* 3. `flag` is only set once a non-interrupted Ok winner has been recorded
FlagImpliesWinner == flag => (first \in {"Optimal", "TimeLimit"})

\* ---- Liveness ----

EventuallyDone == <>Done

=============================================================================
