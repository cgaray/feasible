---------------------------- MODULE ConcurrentLP ----------------------------
\* Formal TLA+ specification of feasible's concurrent LP race protocol
\* (solve_concurrent in src/solve.rs).
\*
\* Models `k` parallel LP variants racing via an mpsc channel and a shared
\* AtomicBool `flag` interrupt. The coordinator prioritizes conclusive
\* outcomes (`Optimal`, `Infeasible`, `TimeLimit`), falls back to non-cancelled
\* `IterLimit` stops (`stopped_fallback`), and retries sequentially (`seq_retried`)
\* if every racer fails with `Err`.

EXTENDS Naturals, FiniteSets

CONSTANTS
    Racers          \* Set of racer IDs, e.g. {1, 2, 3}

Outcomes == {"Optimal", "Infeasible", "TimeLimit", "IterLimit", "Err"}
Conclusive == {"Optimal", "Infeasible", "TimeLimit"}
OkOutcomes == {"Optimal", "Infeasible", "TimeLimit", "IterLimit"}

VARIABLES
    rstate,             \* [Racers -> {"running", "sent"}]
    chan,               \* Set of <<racer, outcome>> messages in flight
    flag,               \* Shared AtomicBool interrupt flag
    received,           \* Set of racers whose messages have been processed
    first,              \* "none" | Conclusive
    stopped_fallback,   \* "none" | "IterLimit"
    err_fallback,       \* "none" | "Interrupted" | "Err"
    seq_retried,        \* TRUE once mutual-Err sequential retry has run
    final_out,          \* "none" | Outcomes
    hadConclusive,      \* Ghost: TRUE if any racer finished with non-cancelled Conclusive
    hadAnyOk            \* Ghost: TRUE if any racer finished with non-cancelled OkOutcomes

vars == <<
    rstate, chan, flag, received, first, stopped_fallback, err_fallback,
    seq_retried, final_out, hadConclusive, hadAnyOk
>>

TypeOK ==
    /\ rstate \in [Racers -> {"running", "sent"}]
    /\ flag \in BOOLEAN
    /\ received \subseteq Racers
    /\ first \in ({"none"} \cup Conclusive)
    /\ stopped_fallback \in {"none", "IterLimit"}
    /\ err_fallback \in {"none", "Interrupted", "Err"}
    /\ seq_retried \in BOOLEAN
    /\ final_out \in ({"none"} \cup Outcomes)
    /\ hadConclusive \in BOOLEAN
    /\ hadAnyOk \in BOOLEAN

Init ==
    /\ rstate = [r \in Racers |-> "running"]
    /\ chan = {}
    /\ flag = FALSE
    /\ received = {}
    /\ first = "none"
    /\ stopped_fallback = "none"
    /\ err_fallback = "none"
    /\ seq_retried = FALSE
    /\ final_out = "none"
    /\ hadConclusive = FALSE
    /\ hadAnyOk = FALSE

\* Racer `r` finishes naturally with one of `Outcomes`
RacerFinish(r, out) ==
    /\ rstate[r] = "running"
    /\ out \in Outcomes
    /\ rstate' = [rstate EXCEPT ![r] = "sent"]
    /\ chan' = chan \cup {<<r, out>>}
    /\ hadConclusive' = (hadConclusive \/ (out \in Conclusive /\ ~(out = "TimeLimit" /\ flag)))
    /\ hadAnyOk' = (hadAnyOk \/ (out \in OkOutcomes /\ ~(out = "TimeLimit" /\ flag)))
    /\ UNCHANGED <<flag, received, first, stopped_fallback, err_fallback, seq_retried, final_out>>

\* Racer `r` observes `flag = TRUE` and aborts early as `Interrupted`
RacerInterrupted(r) ==
    /\ rstate[r] = "running"
    /\ flag = TRUE
    /\ rstate' = [rstate EXCEPT ![r] = "sent"]
    /\ chan' = chan \cup {<<r, "Interrupted">>}
    /\ UNCHANGED <<flag, received, first, stopped_fallback, err_fallback, seq_retried, final_out, hadConclusive, hadAnyOk>>

\* Coordinator receives a racer's message from `chan`
CoordReceive ==
    /\ final_out = "none"
    /\ \E msg \in chan :
        LET r == msg[1]
            out == msg[2]
            cancelled == (out \in {"TimeLimit", "Interrupted"}) /\ flag
            isConclusive == out \in Conclusive
            isOk == out \in OkOutcomes
        IN
        /\ chan' = chan \ {msg}
        /\ received' = received \cup {r}
        /\ IF first = "none" /\ ~cancelled /\ isConclusive THEN
               /\ flag' = TRUE
               /\ first' = out
               /\ stopped_fallback' = stopped_fallback
               /\ err_fallback' = err_fallback
           ELSE IF ~cancelled /\ isOk /\ stopped_fallback = "none" THEN
               /\ flag' = flag
               /\ first' = first
               /\ stopped_fallback' = "IterLimit"
               /\ err_fallback' = err_fallback
           ELSE IF err_fallback = "none" THEN
               /\ flag' = flag
               /\ first' = first
               /\ stopped_fallback' = stopped_fallback
               /\ err_fallback' = IF out = "Interrupted" THEN "Interrupted" ELSE "Err"
           ELSE
               /\ UNCHANGED <<flag, first, stopped_fallback, err_fallback>>
    /\ UNCHANGED <<rstate, seq_retried, final_out, hadConclusive, hadAnyOk>>

\* Once all racers have reported, coordinator finalizes (or retries sequentially on mutual Err)
CoordFinalize ==
    /\ received = Racers
    /\ final_out = "none"
    /\ IF first /= "none" THEN
           /\ final_out' = first
           /\ seq_retried' = FALSE
       ELSE IF stopped_fallback /= "none" THEN
           /\ final_out' = stopped_fallback
           /\ seq_retried' = FALSE
       ELSE
           \* Mutual racer failure (`Err`): sequential fallback with full perturbation/barrier recovery
           /\ seq_retried' = TRUE
           /\ \E seq_res \in Outcomes : final_out' = seq_res
    /\ UNCHANGED <<rstate, chan, flag, received, first, stopped_fallback, err_fallback, hadConclusive, hadAnyOk>>

Done == final_out /= "none"

Terminated == Done /\ UNCHANGED vars

Next ==
    \/ (\E r \in Racers : (\E out \in Outcomes : RacerFinish(r, out)) \/ RacerInterrupted(r))
    \/ CoordReceive
    \/ CoordFinalize
    \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* ---- Safety Invariants ----

AlwaysHasResult == Done => final_out \in Outcomes

\* An `IterLimit` or `Err` from an earlier racer never preempts or drops a conclusive winner
NeverDropsConclusiveWinner ==
    (Done /\ hadConclusive) => final_out \in Conclusive

\* If any racer succeeded (`Optimal`, `Infeasible`, `TimeLimit`, or `IterLimit`), coordinator never returns `Err`
NeverDropsOkForErr ==
    (Done /\ hadAnyOk) => final_out \in OkOutcomes

\* `flag` is only set once a non-cancelled conclusive winner has been recorded
FlagImpliesWinner == flag => (first \in Conclusive)

\* Mutual error across all racers always triggers the sequential fallback
AllErrTriggersSeqRetry ==
    (Done /\ first = "none" /\ stopped_fallback = "none") => seq_retried

\* ---- Liveness ----

EventuallyDone == <>Done

=============================================================================
