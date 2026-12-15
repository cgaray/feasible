------------------------- MODULE LazyOaBnBTrace -------------------------
\* Zero-gap minimization of 2.5 x^2 - 5.5 x + 6 for integer x in 0..2.
\* The three costs coincide with LazyOaBnB.TrueQp (indices shifted by one).
EXTENDS Naturals

Cost(x) == CASE x = 0 -> 6 [] x = 1 -> 3 [] x = 2 -> 5
Opt == 3
VARIABLES phase, best, bound, separated
vars == <<phase, best, bound, separated>>

\* Root rounding has supplied a feasible cutoff. The LP itself has a gap.
Init == /\ phase = "Search"
        /\ best = Opt
        /\ bound = "Open"
        /\ separated = FALSE

\* For this purely integer model, fixing x resolves the whole leaf. An
\* underestimated epigraph needs separation even if polishing succeeds.
Candidate(x, cost, below, cut, resolved) ==
    /\ phase = "Search"
    /\ cost = Cost(x)
    /\ resolved
    /\ below => cut
    /\ separated' = (separated \/ (below /\ cut))
    /\ best' = IF cost < best THEN cost ELSE best
    /\ UNCHANGED <<phase, bound>>

Fractional(polished, resolved, cut) ==
    /\ phase = "Search"
    /\ ~polished /\ ~resolved
    /\ separated' = (separated \/ cut)
    /\ UNCHANGED <<phase, best, bound>>

\* Infeasibility of the cutoff master proves the existing incumbent only
\* when its reported lower bound closes the gap.
Master ==
    /\ phase = "Search"
    /\ \/ /\ separated /\ phase' = "Cutoff" /\ bound' = "Closed"
       \/ /\ phase' = "Interrupted" /\ bound' = "Open"
    /\ UNCHANGED <<best, separated>>

Publish(x, cost) ==
    /\ phase \in {"Cutoff", "Interrupted"}
    /\ cost = Cost(x) /\ cost = best
    /\ phase' = IF phase = "Cutoff" THEN "Optimal" ELSE "Stopped"
    /\ UNCHANGED <<best, bound, separated>>

Terminal == phase \in {"Optimal", "Stopped"} /\ UNCHANGED vars

Next ==
    \/ \E x \in 0..2, z \in {3, 5, 6}, b, c, r \in BOOLEAN : Candidate(x, z, b, c, r)
    \/ \E p, r, c \in BOOLEAN : Fractional(p, r, c)
    \/ Master
    \/ \E x \in 0..2, z \in {3, 5, 6} : Publish(x, z)
    \/ Terminal

Spec == Init /\ [][Next]_vars
TrueIncumbent == best = Opt
CertifiedOptimal == phase = "Optimal" => bound = "Closed" /\ best = Opt
=============================================================================
