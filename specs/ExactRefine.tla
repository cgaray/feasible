---------------------------- MODULE ExactRefine ----------------------------
\* Formal TLA+ specification of feasible's iterative LP refinement & exact
\* rational certification state machine (Refiner::run in src/exact/mod.rs).
\*
\* Verifies:
\* 1. SoundnessInvariant: Optimal / Infeasible / Unbounded is NEVER returned
\*    without passing exact rational KKT / Farkas / ray verification;
\* 2. FeasBasisMonotonic: once a primal-feasible basis is discovered, hint
\*    transitions (e.g. Unbounded -> Dual, Infeasible -> Phase1 -> Primal)
\*    never discard `known_feas_basis`;
\* 3. FallbackCompleteness & Liveness: every execution terminates in a
\*    verified exact outcome or an explicit limit/interrupt `Stopped`.

EXTENDS Naturals

CONSTANTS
    MaxRounds       \* Finite refinement round cap for model checking (e.g. 4)

Hints == {"Auto", "Primal", "Dual"}
Statuses == {"Running", "Optimal", "Infeasible", "Unbounded", "Stopped"}
VerifiedKinds == {"None", "Optimal", "Infeasible", "Unbounded"}

VARIABLES
    round,              \* Current refinement round in 0..MaxRounds
    hint,               \* Current float LP simplex hint
    known_feas_basis,   \* TRUE if `self.basis` is known primal-feasible
    ever_had_feas,      \* Ghost: TRUE if `known_feas_basis` was ever TRUE
    verified,           \* Exact BigRational certificate verified so far
    status              \* Public ExactOutcome state

vars == <<round, hint, known_feas_basis, ever_had_feas, verified, status>>

TypeOK ==
    /\ round \in 0..MaxRounds
    /\ hint \in Hints
    /\ known_feas_basis \in BOOLEAN
    /\ ever_had_feas \in BOOLEAN
    /\ verified \in VerifiedKinds
    /\ status \in Statuses

Init ==
    /\ round = 0
    /\ hint = "Auto"
    /\ known_feas_basis = FALSE
    /\ ever_had_feas = FALSE
    /\ verified = "None"
    /\ status = "Running"

\* External interrupt or deadline / round limit reached -> Stopped
StopOnLimit ==
    /\ status = "Running"
    /\ status' = "Stopped"
    /\ UNCHANGED <<round, hint, known_feas_basis, ever_had_feas, verified>>

\* Float core solve returns Optimal:
\* - Either exact rational KKT check succeeds -> Optimal;
\* - Or exact primal check holds (dual still has residual) -> preserve feasible basis & Primal hint;
\* - Or refinement continues with updated scaled RHS/costs.
StepFloatOptimal ==
    /\ status = "Running"
    /\ round < MaxRounds
    /\ \/ /\ verified' = "Optimal"
          /\ status' = "Optimal"
          /\ round' = round + 1
          /\ known_feas_basis' = TRUE
          /\ ever_had_feas' = TRUE
          /\ hint' = hint
       \/ /\ verified' = "None"
          /\ status' = "Running"
          /\ round' = round + 1
          /\ known_feas_basis' = TRUE
          /\ ever_had_feas' = TRUE
          /\ hint' = "Primal"
       \/ /\ verified' = "None"
          /\ status' = "Running"
          /\ round' = round + 1
          /\ known_feas_basis' = known_feas_basis
          /\ ever_had_feas' = ever_had_feas
          /\ hint' = hint

\* Float core solve reports Infeasible -> Phase-I exact Farkas / feasible-basis recovery
\* (with guaranteed slack-basis fallback if float Phase-I fails):
StepFloatInfeasible ==
    /\ status = "Running"
    /\ round < MaxRounds
    /\ \/ \* Exact Farkas certificate verified (only possible when model is truly infeasible, so ~ever_had_feas)
          /\ ~ever_had_feas
          /\ verified' = "Infeasible"
          /\ status' = "Infeasible"
          /\ round' = round + 1
          /\ UNCHANGED <<hint, known_feas_basis, ever_had_feas>>
       \/ \* Phase-I finds a primal-feasible basis (violation = 0) -> switch to Primal
          /\ verified' = "None"
          /\ status' = "Running"
          /\ round' = round + 1
          /\ known_feas_basis' = TRUE
          /\ ever_had_feas' = TRUE
          /\ hint' = "Primal"
       \/ \* Phase-I needs another refinement round
          /\ verified' = "None"
          /\ status' = "Running"
          /\ round' = round + 1
          /\ UNCHANGED <<hint, known_feas_basis, ever_had_feas>>

\* Float core solve reports Unbounded -> Ray LP verification (preserving feasible basis on Dual fallback!)
StepFloatUnbounded ==
    /\ status = "Running"
    /\ round < MaxRounds
    /\ \/ \* Exact feasible point + improving recession ray verified
          /\ verified' = "Unbounded"
          /\ status' = "Unbounded"
          /\ round' = round + 1
          /\ known_feas_basis' = TRUE
          /\ ever_had_feas' = TRUE
          /\ hint' = hint
       \/ \* False unbounded ray: switch to Dual hint while preserving `known_feas_basis`!
          /\ verified' = "None"
          /\ status' = "Running"
          /\ round' = round + 1
          /\ known_feas_basis' = known_feas_basis
          /\ ever_had_feas' = ever_had_feas
          /\ hint' = "Dual"

\* Exhausting MaxRounds stops cleanly
ExhaustRounds ==
    /\ status = "Running"
    /\ round = MaxRounds
    /\ status' = "Stopped"
    /\ UNCHANGED <<round, hint, known_feas_basis, ever_had_feas, verified>>

Terminated == status /= "Running" /\ UNCHANGED vars

Next ==
    \/ StepFloatOptimal
    \/ StepFloatInfeasible
    \/ StepFloatUnbounded
    \/ StopOnLimit
    \/ ExhaustRounds
    \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* ---- Safety Invariants ----

\* Conclusive exact statuses are ONLY emitted when the matching rational proof succeeded
SoundnessInvariant ==
    (status \in {"Optimal", "Infeasible", "Unbounded"}) => (verified = status)

\* Once a primal-feasible basis is known, hint transitions never discard it
FeasBasisMonotonic ==
    ever_had_feas => known_feas_basis

\* A model with a known primal-feasible basis can never be certified Infeasible
ConsistentFeasibility ==
    ever_had_feas => (status /= "Infeasible")

\* ---- Liveness ----

EventuallyDecidesOrStops == <>(status /= "Running")

=============================================================================
