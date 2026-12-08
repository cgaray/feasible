------------------------- MODULE ExactRefineTrace --------------------------
\* Trace-conformance TLA+ specification for real runs of `solve_exact_lp`
\* (`src/exact/mod.rs`), checked via:
\* `everystate conform -trace <file> specs/ExactRefineTrace.tla`.
\*
\* Verifies on real `Model::solve_exact` executions that:
\* 1. SoundnessInvariant: Optimal / Infeasible / Unbounded is NEVER returned
\*    without passing exact rational KKT / Farkas / ray verification;
\* 2. FeasBasisMonotonic: once `known_feas_basis` is discovered, subsequent
\*    hint transitions never discard it;
\* 3. ConsistentFeasibility: once a primal-feasible basis is known, the solve
\*    never certifies Infeasible.

EXTENDS Naturals

MaxAttempts == 5
Hints == {"Optimal", "Infeasible", "Unbounded", "Stopped"}
Statuses == {"Running", "Optimal", "Infeasible", "Unbounded", "Stopped"}
VerifiedKinds == {"None", "Optimal", "Infeasible", "Unbounded"}

VARIABLES
    attempt,            \* Outer refinement-dispatch loop count in 0..MaxAttempts
    hint,               \* Current Hint variant
    known_feas_basis,   \* TRUE once `known_feas_basis.is_some()`
    ever_had_feas,      \* Ghost: TRUE if `known_feas_basis` was ever TRUE
    verified,           \* Exact certificate kind verified so far
    status              \* Public ExactOutcome state

vars == <<attempt, hint, known_feas_basis, ever_had_feas, verified, status>>

TypeOK ==
    /\ attempt \in 0..MaxAttempts
    /\ hint \in Hints
    /\ known_feas_basis \in BOOLEAN
    /\ ever_had_feas \in BOOLEAN
    /\ verified \in VerifiedKinds
    /\ status \in Statuses

Init ==
    /\ attempt = 0
    /\ known_feas_basis = FALSE
    /\ ever_had_feas = FALSE
    /\ verified = "None"
    /\ \/ /\ status = "Running"
          /\ hint \in {"Optimal", "Infeasible", "Unbounded"}
       \/ /\ status = "Stopped"
          /\ hint = "Stopped"

StepOptimal ==
    /\ status = "Running"
    /\ hint = "Optimal"
    /\ attempt < MaxAttempts
    /\ attempt' = attempt + 1
    /\ \/ \* Exact KKT verification passed
          /\ verified' = "Optimal"
          /\ status' = "Optimal"
          /\ known_feas_basis' = TRUE
          /\ ever_had_feas' = TRUE
          /\ hint' = "Optimal"
       \/ \* Float core reported Infeasible -> switch to Phase-I Farkas proof
          /\ verified' = "None"
          /\ status' = "Running"
          /\ hint' = "Infeasible"
          /\ UNCHANGED <<known_feas_basis, ever_had_feas>>
       \/ \* Float core reported Unbounded -> switch to feasible-point + ray proof
          /\ verified' = "None"
          /\ status' = "Running"
          /\ hint' = "Unbounded"
          /\ UNCHANGED <<known_feas_basis, ever_had_feas>>
       \/ \* Hit iteration/time/interrupt limit
          /\ status' = "Stopped"
          /\ UNCHANGED <<hint, known_feas_basis, ever_had_feas, verified>>

StepInfeasible ==
    /\ status = "Running"
    /\ hint = "Infeasible"
    /\ attempt < MaxAttempts
    /\ attempt' = attempt + 1
    /\ \/ \* Exact Farkas certificate verified
          /\ ~ever_had_feas
          /\ verified' = "Infeasible"
          /\ status' = "Infeasible"
          /\ UNCHANGED <<hint, known_feas_basis, ever_had_feas>>
       \/ \* Phase-I found a primal-feasible basis -> switch to Optimal refinement
          /\ verified' = "None"
          /\ status' = "Running"
          /\ hint' = "Optimal"
          /\ known_feas_basis' = TRUE
          /\ ever_had_feas' = TRUE
       \/ \* Hit limit
          /\ status' = "Stopped"
          /\ UNCHANGED <<hint, known_feas_basis, ever_had_feas, verified>>

StepUnbounded ==
    /\ status = "Running"
    /\ hint = "Unbounded"
    /\ attempt < MaxAttempts
    /\ attempt' = attempt + 1
    /\ \/ \* Exact feasible point + improving recession ray verified
          /\ verified' = "Unbounded"
          /\ status' = "Unbounded"
          /\ known_feas_basis' = TRUE
          /\ ever_had_feas' = TRUE
          /\ hint' = "Unbounded"
       \/ \* Ray LP showed bounded -> switch to Optimal refinement with known feasible basis
          /\ verified' = "None"
          /\ status' = "Running"
          /\ hint' = "Optimal"
          /\ known_feas_basis' = TRUE
          /\ ever_had_feas' = TRUE
       \/ \* Zero-objective feasibility LP reported Infeasible
          /\ verified' = "None"
          /\ status' = "Running"
          /\ hint' = "Infeasible"
          /\ UNCHANGED <<known_feas_basis, ever_had_feas>>
       \/ \* Hit limit
          /\ status' = "Stopped"
          /\ UNCHANGED <<hint, known_feas_basis, ever_had_feas, verified>>

ExhaustAttempts ==
    /\ status = "Running"
    /\ attempt = MaxAttempts
    /\ status' = "Stopped"
    /\ UNCHANGED <<attempt, hint, known_feas_basis, ever_had_feas, verified>>

Terminated == status /= "Running" /\ UNCHANGED vars

Next ==
    \/ StepOptimal
    \/ StepInfeasible
    \/ StepUnbounded
    \/ ExhaustAttempts
    \/ Terminated

Spec == Init /\ [][Next]_vars

\* ---- Safety Invariants ----

SoundnessInvariant ==
    (status \in {"Optimal", "Infeasible", "Unbounded"}) => (verified = status)

FeasBasisMonotonic ==
    ever_had_feas => known_feas_basis

ConsistentFeasibility ==
    ever_had_feas => (status /= "Infeasible")

=============================================================================
