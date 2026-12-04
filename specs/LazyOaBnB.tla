---------------------------- MODULE LazyOaBnB ----------------------------
\* Formal TLA+ specification of feasible's single-tree Quesada-Grossmann
\* outer-approximation MIQP branch-and-bound protocol (src/qp/miqp.rs +
\* src/mip/search.rs).
\*
\* Models a 3-assignment convex MIQP where linear master relaxations
\* under-approximate the quadratic objective (`LpUnder[a] <= TrueQp[a]`)
\* until an OA cut is separated at `a`. Verifies that:
\* 1. Under-estimated master LP objectives are NEVER accepted as incumbents;
\* 2. `z_inc` only ever holds true QP-evaluated feasible objectives (`polished`);
\* 3. `min(pruned_bound, z_inc)` remains a valid global lower bound (`<= TrueOpt`);
\* 4. When `Gap = 0`, termination proves the exact global MIQP optimum.

EXTENDS Naturals, FiniteSets

Assignments == {1, 2, 3}
Inf == 100

\* Assignment 1 looks optimal in the initial LP master (0), but its true QP
\* cost is 6; Assignment 2 is the true global MIQP optimum (3); Assignment 3 is 5.
LpUnder == [a \in Assignments |-> CASE a = 1 -> 0 [] a = 2 -> 2 [] a = 3 -> 5]
TrueQp  == [a \in Assignments |-> CASE a = 1 -> 6 [] a = 2 -> 3 [] a = 3 -> 5]
TrueOpt == 3

Min2(x, y) == IF x <= y THEN x ELSE y
SetMin(S) == CHOOSE x \in S : \A y \in S : x <= y

\* Effective master LP lower bound over subset `S` given tight OA cuts `cuts`
MasterObj(S, cuts) ==
    SetMin({IF a \in cuts THEN TrueQp[a] ELSE LpUnder[a] : a \in S})

MasterArgMin(S, cuts) ==
    CHOOSE a \in S :
        (IF a \in cuts THEN TrueQp[a] ELSE LpUnder[a]) = MasterObj(S, cuts)

CONSTANTS
    Gap             \* Allowed integer gap slack (e.g. 0)

VARIABLES
    open,           \* Set of open node subsets `S \subseteq Assignments` (`S /= {}`)
    cuts,           \* Set of assignments whose exact OA epigraph cut is in the global pool
    z_inc,          \* Best true-QP incumbent objective (`Inf` if none)
    pruned_bound,   \* Minimum proven bound among gap-pruned nodes (`Inf` if none)
    done            \* TRUE when open = {}

vars == <<open, cuts, z_inc, pruned_bound, done>>

Cutoff == IF z_inc = Inf THEN Inf ELSE (IF z_inc > Gap THEN z_inc - Gap ELSE 0)

TypeOK ==
    /\ \A S \in open : S \subseteq Assignments /\ S /= {}
    /\ cuts \subseteq Assignments
    /\ z_inc \in (0..Inf)
    /\ pruned_bound \in (0..Inf)
    /\ done \in BOOLEAN

Init ==
    /\ open = {Assignments}
    /\ cuts = {}
    /\ z_inc = Inf
    /\ pruned_bound = Inf
    /\ done = FALSE

\* Prune an open node whose master LP lower bound cannot beat `Cutoff`
PruneNode(S) ==
    /\ ~done
    /\ S \in open
    /\ LET lp_z == MasterObj(S, cuts) IN
       /\ lp_z >= Cutoff
       /\ open' = open \ {S}
       /\ pruned_bound' = Min2(pruned_bound, lp_z)
    /\ UNCHANGED <<cuts, z_inc, done>>

\* Integer-candidate lazy callback at node `S`:
\* Evaluates true QP (`polished`) to update `z_inc`, separates OA cut if `eta < TrueQp[a]`,
\* and either re-solves/branches (if `Cardinality(S) > 1`) or closes the leaf (`Cardinality(S) = 1`, `leaf_resolved`).
ProcessCandidate(S) ==
    /\ ~done
    /\ S \in open
    /\ LET lp_z == MasterObj(S, cuts)
           a    == MasterArgMin(S, cuts)
           qp_z == TrueQp[a]
           new_inc == Min2(z_inc, qp_z)
       IN
       /\ lp_z < Cutoff
       /\ z_inc' = new_inc
       /\ IF a \notin cuts /\ LpUnder[a] < qp_z THEN
              \* Violated OA cut added; leaf is resolved if S = {a}, else node stays open (or splits)
              /\ cuts' = cuts \cup {a}
              /\ open' = IF Cardinality(S) = 1 THEN open \ {S} ELSE open
          ELSE
              \* Cut already tight at `a`: if singleton leaf, resolved; if internal (`|S| > 1`), force branch!
              /\ cuts' = cuts
              /\ IF Cardinality(S) = 1 THEN
                     open' = open \ {S}
                 ELSE
                     \E split \in S :
                         open' = (open \ {S}) \cup {{split}, S \ {split}}
    /\ UNCHANGED <<pruned_bound, done>>

\* Standard branching on an open multi-assignment node `S`
BranchNode(S) ==
    /\ ~done
    /\ S \in open
    /\ Cardinality(S) > 1
    /\ MasterObj(S, cuts) < Cutoff
    /\ \E a \in S :
        open' = (open \ {S}) \cup {{a}, S \ {a}}
    /\ UNCHANGED <<cuts, z_inc, pruned_bound, done>>

Finish ==
    /\ ~done
    /\ open = {}
    /\ done' = TRUE
    /\ UNCHANGED <<open, cuts, z_inc, pruned_bound>>

Terminated == done /\ UNCHANGED vars

Next ==
    \/ \E S \in open : PruneNode(S) \/ ProcessCandidate(S) \/ BranchNode(S)
    \/ Finish
    \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* ---- Safety Invariants ----

\* Incumbent is NEVER polluted by an under-approximated master LP value
IncumbentIsTrueQpFeasible ==
    (z_inc < Inf) => \E a \in Assignments : z_inc = TrueQp[a]

\* Proven global bound `min(pruned_bound, z_inc)` never exceeds `TrueOpt`
ValidDualBound ==
    done => Min2(pruned_bound, z_inc) <= TrueOpt

\* With zero gap, termination finds the exact MIQP global optimum and proves 0 gap
ExactOptimumOnZeroGap ==
    (done /\ Gap = 0) => (z_inc = TrueOpt /\ Min2(pruned_bound, z_inc) = TrueOpt)

\* ---- Liveness ----

EventuallyDone == <>done

=============================================================================
