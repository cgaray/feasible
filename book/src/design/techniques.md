# Techniques survey: what CPLEX, Gurobi, HiGHS (and SCIP/Xpress) publish, and what we should build next

Status: research note, November 2026. Clean-room: everything here is from
papers, theses, talks/slides, official documentation, parameter references and
release notes, plus black-box runs of the HiGHS *binary* (logs and option
switches only). No solver source code was read.

Contents

1. [Executive summary: top 10](#1-executive-summary-top-10)
2. [The pds-20 presolve question (measured)](#2-the-pds-20-presolve-question-measured)
3. [Other LP and MIP measurements](#3-other-lp-and-mip-measurements)
4. [Survey: LP techniques by solver](#4-survey-lp-techniques-by-solver)
5. [Survey: MIP techniques by solver](#5-survey-mip-techniques-by-solver)
6. [Gap analysis, ranked](#6-gap-analysis-ranked)
7. [Implementation sketches for the top 10](#7-implementation-sketches-for-the-top-10)
8. [References](#8-references)

---

## 1. Executive summary: top 10

Ranked by expected impact on our benchmark weaknesses, divided by effort.
Effort: S = up to 2 days, M = 1-2 weeks, L = 3+ weeks.

| # | Item | Targets | Expected impact | Effort |
|---|---|---|---|---|
| 1 | **Implied-free detection from *all* rows of a column** in the aggregator (plus doubletons), net-non-zero fill control, worklist-driven presolve | pds-*, ken-*, MIPLIB relaxations | pds-20: 27304 -> 11645 rows, LP 5.35 s -> 2.85 s (measured prototype) | **S** |
| 2 | **Per-iteration cost of the dual simplex** on hypersparse LPs: infeasibility lists for CHUZR, pattern-restricted primal/dual updates, fused BFRT FTRAN, PRICE switch, refactor triggers (Hall & McKinnon 2005; Huangfu & Hall 2015) | neos-631710 (same iterations, 2.5-3x slower), ex9/ex10, map10, atlanta-ip, irish, all node LPs | 1.5-2.5x on the LP set; also speeds every MIP node | M |
| 3 | **Network-design cuts: lifted flow covers + MCF cut-set c-MIR** (Achterberg & Raack 2010), more aggressive root cut loop | n5-3 (root bound 5854 vs HiGHS 7720; opt 8105), aflow30a | Achterberg & Raack: ~2x on network design MIPs; n5-3 likely solvable | M |
| 4 | **Presolve parity**: linearly dependent equations, parallel rows, dominated columns via full implied dual bounds, dual-implied-free singletons, forcing columns, second-round passes | cuanza (6564 dep. eqs + 1728 parallel rows), irish (65k vs 73k rows), map10, atlanta-ip | 10-25% smaller LPs, fewer degenerate iterations | M |
| 5 | **Cuts at tree nodes + global cut pool** (engine row add/delete, local cuts) | n5-3, aflow30a, neos17, neos-911970 | Cuts are the biggest single MIP component in CPLEX ablations; HiGHS separates in the tree on all four | L |
| 6 | **Symmetry (orbital fixing / orbitopes) + multiple restarts** | neos-911970 (HiGHS finds 15 generators and restarts; 768 nodes vs our 300k+) | Orders of magnitude on symmetric models | M-L |
| 7 | **Root sub-MIP / Feasibility Jump / local-branching heuristics, scheduled after the cut loop** | n5-3 (HiGHS root incumbent 8260 vs our 16254), neos17 (HiGHS's first incumbent is from FJ) | Earlier pruning; less tree | S-M |
| 8 | **Reliability branching done right** (per-direction reliability, look-ahead, adaptive SB iteration limits, SB with propagation, hybrid inference/conflict score) | all MIP | 10-40% fewer nodes typical | S-M |
| 9 | **Concurrent race resources**: barrier gets `threads-1`, presolve once, nested-dissection ordering, tree-parallel Cholesky | irish, large LPs where barrier wins | 1.5-3x where barrier wins | M |
| 10 | **Deterministic parallel B&B + racing ramp-up** | variance, neos17/aflow30a | reproducibility; better early use of 16 cores | M |

The pds-20 answer in one paragraph: HiGHS's reduction is dominated by its
**"Aggregator"** rule (20943 rows and 20943 columns removed in 23 calls),
followed by doubleton equations (2774), dominated columns (6000 columns),
singleton rows (867) and parallel rows/columns (171 rows, 2921 columns).
Switching the aggregator off (`presolve_rule_off = 4096`) leaves HiGHS at
29792 rows - *worse* than our 27304. Our aggregator already exists; it fails
because it decides "implied free" using only the substitution row. The flow
columns' bounds (`x >= 0`, `x <= u`) are implied by the *other* node balance
equation or the joint capacity row they appear in. A prototype that checks
the column's bounds against **all** rows of the column (safe one-level
implied bounds, recomputed on demand) took our pds-20 presolve from 27304 to
11645 rows (9309 with looser fill) and the single-thread LP solve from 5.35 s
to 2.85 s, same objective. Details in section 2.

---

## 2. The pds-20 presolve question (measured)

### 2.1 Model structure

pds-20 (Kennington "patient distribution system"; joint capacity rows of length up to 11 suggest 11 commodities):
33874 rows (31351 equalities = node balance per commodity, 2447 `<=` joint
arc-capacity rows of length 5, 6 or 11), 105728 columns, all coefficients
+-1. 86984 columns sit in exactly two equality rows (an arc of one
commodity); 18744 columns sit in two equality rows plus one capacity row.
70840 columns have no upper bound. Equality row lengths range from 1 to 34
(median ~5).

### 2.2 HiGHS 1.15.1 per-rule statistics

`highs --options_file opts` with `presolve_rule_logging = true`:

| Rule | Rows removed | Cols removed | Calls |
|---|---|---|---|
| Empty row | 76 | 0 | 76 |
| Singleton row | 867 | 779 | 867 |
| Redundant row | 284 | 0 | 284 |
| Fixed column | 0 | 484 | 484 |
| Dominated col | 0 | 6000 | 6000 |
| Free col substitution | 16 | 16 | 16 |
| Doubleton equation | 2774 | 2774 | 2774 |
| Dependent equations | 11 | 0 | 1 |
| **Aggregator** | **20943** | **20943** | **23** |
| Parallel rows and columns | 171 | 2921 | 5 |
| **Total** | 25142 | 33917 | |

Result 8732 rows, 71811 columns, 167672 non-zeros (from 230200), dual simplex
12732 iterations, 2.15 s total.

Ablations with `presolve_rule_off` (bit masks found empirically; the mapping
of bits to log lines is not one-to-one):

| Mask | Effect | Rows after | Iterations | Time |
|---|---|---|---|---|
| none | baseline | 8732 | 12732 | 1.5 s |
| 4096 | Aggregator off (dominated col also disappears: dominations only appear after aggregation) | **29792** | 28600 | 2.85 s |
| 512 | Doubleton equations off (aggregator picks up the slack: 23225) | 8766 | 11724 | 1.6 s |
| 1024 | Dominated col + dependent equations off | 8918 | 13764 | 1.6 s |
| 8192 | Parallel rows/columns off | 8967 | 11865 | 1.35 s |

So the aggregator is essentially the whole story; each other rule is worth a
few percent. "23 calls" means the aggregator runs as a batch pass (like ours),
not per candidate.

### 2.3 Our presolve on pds-20

`FEASIBLE_DEBUG=1` op counts (one presolve): ~2722 Aggregate, ~2261 Doubleton,
~647 SingletonRow, ~616 ForcingRow, ~99 DupCol -> 27304 rows, 98899 columns,
216869 non-zeros. Dual simplex: 33767 iterations, 5.35 s (`--no-concurrent`).

Why our aggregator stops early: `Work::aggregate` in `src/presolve.rs` calls
`implied_free_by(j, i, a)`, which asks whether *row i itself* (the row used
for substitution) implies `l_j <= x_j <= u_j` from the other columns' bounds.
In a flow-conservation row `x_out1 + x_out2 - x_in1 - x_in2 = 0` with
uncapacitated arcs this is almost never true (the other columns have
infinite upper bounds). But `x_out1`'s lower bound `0` is typically implied by
its *other* node row (where it is the only in-arc, or where the other arcs
are bounded) or its upper bound by the joint capacity row
`sum_k x_ak <= u_a` (all other terms `>= 0`).

### 2.4 Prototype (scratch copy, not committed)

Change: in the aggregator, a bound of `x_j` counts as implied if **any** row
containing `x_j` implies it, using the *explicit* bounds of the other columns
in that row (no cascaded implied bounds, recomputed on demand per candidate,
so substitutions already done are reflected). This avoids the circular
reasoning trap of cached, cascaded implied bounds: a dropped bound of `x_j`
is supported only by bounds that are explicit *at that moment*; a
supporting bound that is dropped later is itself supported by columns
still present then (never by `x_j`, which is gone), so the support relation
is acyclic in time and every dropped bound remains implied by the reduced
system.

| Variant | Rows | Cols | NNZ | Iterations | LP time (1 thread) |
|---|---|---|---|---|---|
| current (row <= 8, fill <= 24) | 27304 | 98899 | 216869 | 33767 | 5.35 s |
| larger limits only (row <= 40, fill <= 1000) | 27148 | 98680 | 216431 | 33877 | 5.2 s |
| cascaded implied bounds, substitution row only (unsafe) | 25889 | 97484 | 217307 | 27391 | 4.9 s |
| **all-rows implied bounds, row <= 8, fill <= 24** | **11645** | 83323 | 198925 | 15458 | **2.85 s** |
| all-rows, row <= 40, fill <= 12 | 9309 | 80936 | 191011 | 14286 | 3.0 s |
| all-rows, row <= 40, fill <= 200 | 7295 | 78845 | 299022 | 16101 | 6.6 s |
| HiGHS | 8732 | 71811 | 167672 | 12732 | 1.5 s (+ HiGHS simplex) |

All variants reach the same objective 2.382165864000e10. Take-aways:

* The fix is local (one predicate) and worth ~1.9x on this model by itself.
* Fill must be controlled by *net* non-zero change, not just by row/column
  length: the fill-200 variant removes more rows but adds 100k non-zeros and
  is slower. HiGHS reduces non-zeros by 27%. Use a Markowitz-style score
  `(|row|-1)(|col|-1)` and accept a substitution only if the net non-zero
  delta is `<= maxfill` (Gurobi's `AggFill`, CPLEX's "aggregator fill"
  parameter, Achterberg et al. 2020 Sec. 3.3 on aggregation fill limits).
* The remaining gap to HiGHS (columns 83k vs 72k) is dominated columns
  (6000; ours uses only singleton-column dual bounds) and parallel columns.

---

## 3. Other LP and MIP measurements

### 3.1 LP relaxations

LP relaxations, HiGHS 1.15.1 (`solve_relaxation = true`, default
threads/concurrency) versus ours (default concurrent race), same machine, run
back to back. "exp" is the prototype aggregator from section 2.4.

| Instance | HiGHS presolved rows (from) | HiGHS rules that matter | Ours presolved rows | HiGHS time / iters | Ours time / iters |
|---|---|---|---|---|---|
| irish-electricity | 65147 (104259) | singleton row 16066, free col substitution 9850, aggregator 4643, forcing row 3777, parallel rows 1694 (+2389 cols), empty col 5481 | 73041 | 48 s / 52228 | 94 s |
| neos-631710 | 169576 (no reduction) | none | (no reduction) | 23.8 s / 13194 | 57-78 s / 14188 |
| neos-5049753-cuanza | 313956 (322248) | **dependent equations 6564**, **parallel rows 1728** | no reduction (we have neither rule) | 27.7 s / 27670 | 34-38 s |
| ex10 | 62931 (69608) | singleton/redundant rows, parallel rows 81 | 63016 | 51 s / 28366 | 69 s |
| ex9 | 33678 (40962) | same pattern | 33846 | 16.6 s / 13171 | 24-25 s |
| map10 | 49894 (328818) | singleton row 269768, dominated col 18827 | not measured (debug op dump too slow) | 6.05 s / 36024 | 13.2 s / 21750 |
| atlanta-ip | 19779 (21732) | dominated col 29608, doubleton 719, forcing row 775 | 20701 | 5.2 s / 15270 | 10.1 s |

(Machine was shared between runs, so absolute times are noisy by ~20%; the
prototype aggregator from 2.4 changes none of these models.)

Observations:

* **neos-631710 is the cleanest signal**: no presolve, same iteration count
  (14188 vs 13194), yet we are ~2.5-3x slower. That is pure per-iteration
  cost: hypersparse CHUZR/PRICE/update overheads (rank 2 below, Hall &
  McKinnon 2005). The same per-iteration gap shows on ex9/ex10 (presolved
  sizes nearly identical to HiGHS) and map10 (we need *fewer* iterations
  than HiGHS but are still 2x slower).
* **cuanza**: HiGHS removes 6564 linearly dependent equations and 1728
  parallel rows; we implement neither. Dependent equations make the dual
  degenerate (free duals), costing iterations.
* **irish-electricity**: our presolve ends 12% larger (73041 vs 65147
  rows). HiGHS's first round reaches 73507 (about where we stop); its second
  round (parallel rows/columns, forcing rows with dual arguments, aggregator
  on the reduced model) gets the rest. Still, the 2x time gap is mostly
  LP speed, not size.
* **atlanta-ip**: HiGHS removes 29608 dominated columns (we remove a similar
  number of columns overall: 18485 vs 17392 remaining), 1.9x time gap again
  per-iteration.

### 3.2 MIP measurements (HiGHS 1.15.1 default, 60 s; ours 16 threads, 30 s)

| Instance | Structure | HiGHS | Ours | What HiGHS's log shows |
|---|---|---|---|---|
| n5-3 | 2400 continuous flows (3 balance rows + 1 capacity row each), 150 integer capacity modules with coefficients 7 / 31 / 255 | optimal 8105 in 9.8 s, 173 nodes; **root bound 3801 -> 7720 after cuts**; root incumbent 8260 from sub-MIP ("L") | finds 8105 but bound 7908 after 87k nodes (time limit); **root bound 2884 -> 5854** after 10 rounds; first incumbent 16254 | 10026 cuts generated at root, 477 in the LP; cuts also separated in the tree |
| neos-911970 | 840 binaries (35 x 24 assignment, each in 1 `=`, 1 `>=`, 2 `<=` rows), 48 continuous overflow columns | optimal 54.76 in 4.3 s, 768 nodes; root bound 23.3 -> 53.6 | best 55.04, bound 54.53 after 300k+ nodes; root bound 52.1 after 20 rounds | **symmetry: 15 generators**; cut count resets in the root log -> **several root restarts**; incumbents from sub-MIP at root |
| aflow30a | fixed-charge flow | optimal in 8.8 s, 1164 nodes; root bound 983 -> 1104.7, root incumbent 1200 (sub-MIP) | (~2x slower per README) | restarts at the root; cuts in the tree |
| neos17 | | optimal in 5.0 s, 1423 nodes | (~2x slower) | **first incumbent from Feasibility Jump ("J") before the root LP**; root restarts |

Conclusions: n5-3 is a **root cut strength** problem (we close 2970 of the
5222-point gap HiGHS closes); network-design cut-set inequalities with the
three module sizes as MIR divisors are the textbook remedy. neos-911970 is
a **symmetry + restart + root heuristics** problem (bins are interchangeable
in groups). Root sub-MIP heuristics run right after the cut loop give HiGHS
near-optimal incumbents on all four.

---

## 4. Survey: LP techniques by solver

### 4.1 What the literature credits for fast LP on large sparse problems

Bixby (2002) measured the progress of CPLEX from 1988 to 2002 and attributes
the bulk of the *algorithmic* speedup (roughly three orders of magnitude,
independent of hardware) to:

1. **Dual simplex as the default** with **dual steepest edge** pricing
   (Forrest & Goldfarb 1992) - on large models the dual is usually much
   faster than primal; the dual simplex became the default simplex in CPLEX
   because of this.
2. **Bound flipping ("long step") ratio test** for boxed variables (Fourer
   1994; Maros 2003; Kostina 2002).
3. **Presolve** (Andersen & Andersen 1995 style), which is particularly
   important for dual simplex because degenerate structure is removed.
4. **Sparse linear algebra exploiting hypersparsity**: sparse FTRAN/BTRAN,
   row-wise PRICE, LU update with Forrest-Tomlin, and avoiding `O(m)`
   operations per iteration (Bixby 2002 discusses "taking advantage of
   sparsity in the right-hand side"; formalized by Hall & McKinnon 2005).
5. **Barrier** with good orderings and dense column handling, plus crossover;
   barrier wins on very large problems and the two are complementary.

Koberstein (2005 thesis; 2008 COAP) is the most complete public description of
a fast dual simplex (bound flipping, Harris + bound shifting, cost
perturbation, dual phase 1 variants (Pan's method, artificial bounds,
subproblem approach), and LU update choices). We already implement most of
it.

Hall & McKinnon (2005) show that on hypersparse LPs (many network-like and
MIPLIB relaxations) the work per iteration is dominated by operations that
are `O(m)` unless special care is taken: (a) **CHUZR** with an
infeasibility *list* maintained incrementally rather than a full scan, (b)
**hypersparse FTRAN/BTRAN** (Gilbert-Peierls DFS), (c) **row-wise PRICE**
with a switch to column-wise when the BTRAN result is dense, (d) maintaining
the **pivotal row only over the non-zero pattern**, and (e) a **bound
update / primal update** restricted to the FTRAN pattern. Huangfu & Hall
(2015) add **collective/multiple update techniques** (product form vs
Forrest-Tomlin vs alternate product form) and Huangfu & Hall (2018)
**PAMI/SIP parallel dual simplex**.

### 4.2 CPLEX

| Area | Published technique | Source |
|---|---|---|
| Simplex | Dual simplex default, DSE (several variants, "steepest edge with initial norms"), bound flipping, perturbation, sifting for wide LPs, network simplex on extracted embedded networks (NetFind) | Bixby 2002; CPLEX parameter reference (`DPriInd`, `NetFind`, `LPMethod`) |
| Barrier | Primal-dual predictor-corrector, ordering choices AMD / approximate minimum fill / nested dissection (`BarOrder`), dense column handling (`BarColNz`), homogeneous self-dual option, crossover (primal/dual) | CPLEX parameter reference |
| Concurrent | `LPMethod = concurrent`: dual, primal, barrier in parallel threads; barrier gets the remaining threads | CPLEX docs |
| Presolve | Aggregator with fill limit (`AggFill`, `AggInd`), dependency checker (`DepInd`), presolve dual (`PreDual`: solve the dual), reduced-cost / dual reductions | Bixby 2002; Achterberg et al. 2020 (authors ex-CPLEX); CPLEX docs |
| Scaling | Equilibration / geometric scaling (`ScaInd`) | CPLEX docs |

### 4.3 Gurobi

| Area | Published technique | Source |
|---|---|---|
| Simplex | Dual simplex default for MIP node LPs; primal and dual; `DegenMoves`; sifting (`Sifting`, `SiftMethod`) for LPs with many more columns than rows; **network simplex** (`NetworkAlg`, added in 10.0) for pure network LPs | Gurobi parameter reference; 10.0 release notes |
| Barrier | `BarOrder` (AMD vs nested dissection; default chooses), `BarHomogeneous`, `BarCorrectors`, `BarConvTol`; dense columns; crossover (`Crossover`, `CrossoverBasis`) | Gurobi docs |
| First-order | GPU/CPU **PDHG/PDLP** (12.x) for very large LPs, with crossover | Gurobi 12 release notes; Applegate et al. 2021 |
| Concurrent | `Method = -1/3/4/5`: non-deterministic and deterministic concurrent (simplex + barrier); barrier gets most threads | Gurobi docs |
| Presolve | `Presolve` level, `Aggregate` (0/1/2), `AggFill`, `PreDual` (dualize), `PreDepRow` (dependent rows), `PreSparsify` (sparsification), `PreSOS1/2`, `PreQLinearize` | Gurobi docs; Achterberg et al. 2020 (Gurobi authors) |
| Numerics | Numerical guidelines, `NumericFocus`, `Quad` (quad precision), `ScaleFlag` (incl. geometric) | Gurobi numerical guidelines |

Achterberg, Bixby, Gu, Rothberg & Weninger (2020) is the reference for what
Gurobi's presolve does; for LP-relevant rules they describe (Sections 3-5):
singleton rows, singleton columns (incl. **dual-implied free** column
singletons), **implied free variable aggregation with fill control**,
doubleton equations, **parallel rows** and **parallel columns** (hash-based),
**dominated columns** using **implied dual bounds** propagated over all
columns, **linearly dependent rows** (via a sparse LU on the equality
subsystem), **sparsification** (adding multiples of equations to cancel
non-zeros, Chang & McCormick 1993), and **dual fixing / dual substitution**.
Their ablation shows each rule individually small on average but some huge on
specific families - exactly the pds-20 pattern.

### 4.4 HiGHS

| Area | Published technique | Source |
|---|---|---|
| Dual simplex | DSE, bound flipping, Harris, cost perturbation, **hypersparsity** (Hall & McKinnon 2005), **PAMI / SIP** parallelism (Huangfu & Hall 2018), update techniques (Huangfu & Hall 2015) | Papers; HiGHS docs |
| Crash | **Idiot crash** (quadratic penalty, from CLP's idea) | Galabova & Hall 2020; Galabova 2022 thesis |
| Presolve | Presolve of HiGHS 1.x (MIP/presolve developers include L. Gottwald, PaPILO co-author): singleton rows/cols, forcing/redundant rows, dominated columns, free column substitution, doubleton equations, **aggregator**, **dependent equations** (time-limited), **parallel rows and columns**, empty rows/cols; logged per rule | Galabova 2022 thesis (postsolve); Gleixner, Gottwald & Hoen 2023 (PaPILO); HiGHS options reference (`presolve_rule_logging`, `presolve_rule_off`) |
| IPM | IPX (Schork & Gondzio 2020: basis-preconditioned CG, crossover), newer HiPO (direct factorization) | Schork & Gondzio 2020; release notes |
| First-order | **PDLP** (cuPDLP-C port) | release notes; Lu & Yang 2023 |
| Parallel | concurrent simplex/IPM, PAMI | docs |

### 4.5 SCIP / PaPILO, Xpress, MOSEK (informative extras)

* **PaPILO** (Gleixner, Gottwald & Hoen 2023): parallel presolve with
  transaction-based conflict resolution; presolvers run in parallel on a
  read-only snapshot and propose reductions that are applied after locking
  checks. The paper and Achterberg et al. (2020) both treat substitution of
  *implied free* columns, where the implying bounds may come from any row
  of the column, with fill limits; the general lesson (also visible in the
  HiGHS ablation above) is to keep row activities incrementally and test
  implied-freeness over all rows of a column, and not to *tighten* the
  explicit bounds of continuous columns in LP presolve (tightened bounds
  make the LP more degenerate) but to keep implied bounds separately.
* **Xpress** (Berthold, Farmer, Heinz & Perregaard 2018): parallel dual
  simplex details, deterministic parallel MIP; "Xpress barrier" uses nested
  dissection and multiple threads.
* **MOSEK** (Andersen & Andersen 2000): homogeneous self-dual IPM,
  presolve-for-IPM (Gondzio 1997; free variable splitting, dense columns).
* **Gondzio (1997)** presolve for IPMs: dominated/dual-implied free columns,
  duplicate rows, and "making the matrix sparser".

### 4.6 Barrier specifics that matter on large sparse LPs

* **Ordering**: AMD is good for most; **nested dissection** (George 1973;
  Karypis & Kumar 1998) is much better on large network-like / 2D-3D
  structured normal matrices (multicommodity flow, energy models). CPLEX and
  Gurobi expose both and pick automatically.
* **Parallel supernodal Cholesky** (tree parallelism over the elimination
  tree + parallel dense BLAS-3 updates) - the barrier's per-iteration cost is
  almost entirely the factorization, so barrier must get most cores in a
  concurrent race.
* **Dense columns**: Schur-complement / Sherman-Morrison (we have this) or
  product-form Cholesky (Andersen 1996).
* **Crossover**: Bixby & Saltzman (1994) "Recovering an optimal LP basis from
  an interior point solution"; Andersen & Ye (1996); crossover should
  start from a crash basis built from the "most interior/most at-bound"
  ordering and push with the dual first when dual degenerate (Gurobi docs
  `CrossoverBasis`).

---

## 5. Survey: MIP techniques by solver

### 5.1 Feature-impact studies

* Bixby, Fenelon, Gu, Rothberg & Wunderling (2004), CPLEX 8.0 feature
  ablation. The figures usually quoted from it (and from Bixby's later
  talks) are slowdowns when a feature is switched off of roughly: **cuts**
  ~54x, **presolve** ~11x, **variable selection** ~3x, **heuristics**
  ~1.4x, node presolve ~1.3x. (These numbers are quoted from secondary
  sources and were not re-checked against the chapter.) Gomory, MIR, flow
  covers and knapsack covers were the most important cut families.
* Achterberg & Wunderling (2013) repeat this for CPLEX 12.5: cuts and
  presolve remain the two largest components; local cuts and node presolve
  are small but positive; heuristics matter mostly for time-to-first-solution.
* Achterberg (2007 thesis, SCIP): branching rules (reliability vs others),
  node selection, conflict analysis, restarts, cut selection each quantified.

### 5.2 Presolve (MIP)

Achterberg et al. (2020) (Gurobi), Gamrath, Koch, Martin, Miltenberger &
Weninger (2015) (SCIP), Savelsbergh (1994): bound and coefficient
tightening, **clique merging** and **clique extraction** from set packing,
**implied integer detection**, **dual substitution**/dual fixing,
**dominated columns** (Gamrath et al. 2015 parallel-column style dominance
with locks), **probing** with implication graph, **GCD-based** tightening,
**two-row bound tightening**, **symmetric/parallel row** detection,
**restart presolve** after root fixings. HiGHS MIP uses the same presolve as
LP plus probing, clique table and implied-integer detection (HiGHS docs).

### 5.3 Cuts and cut management

| Topic | Technique | Source |
|---|---|---|
| Families | GMI, c-MIR with path aggregation, flow covers (lifted), knapsack covers (lifted, GUB), cliques, implied bounds, zero-half, multi-commodity flow / cut-set, lift-and-project | Marchand & Wolsey 2001; Gu, Nemhauser & Savelsbergh 1998/1999; Achterberg & Raack 2010; Andreello, Caprara & Fischetti 2007; Balas, Ceria & Cornuéjols 1996 |
| Selection | Efficacy, parallelism, objective parallelism, integer support; adaptive scoring | Wesselmann & Suhl 2012; Achterberg 2007; Turner et al. 2023 |
| Cut pool | Global pool, cuts aged and re-separated, "lazy" activation in tree | Achterberg 2007; Gurobi/CPLEX docs (`CutPasses`, `CutAgg`, cut-specific params) |
| Local cuts | Separation at tree nodes (depth-limited frequency) with cuts valid in the subtree; global cuts from tree nodes added to the pool | Balas et al. 1996; Achterberg & Wunderling 2013 ("local cuts" component); SCIP `separating/freq`, `maxroundsnode` |
| Numerics | Safe GMI: coefficient ranges, dynamism limits, support limits | Cook, Dash, Fukasawa & Goycoolea 2009 |

### 5.4 Branching

* **Reliability branching** (Achterberg, Koch & Martin 2005): strong-branch on
  a candidate while its pseudocost has fewer than `eta_rel` (4-8)
  observations **in each direction**; candidates sorted by pseudocost score;
  **look-ahead** stop after `lambda` (4-8) candidates without improvement;
  strong-branching iteration limit relative to average LP iterations;
  **infeasible strong-branch child fixes the variable**; both children's
  bounds update node lower bound.
* **Hybrid branching** (Achterberg & Berthold 2009): score = weighted sum of
  pseudocost, **inference** (number of propagated bound changes), **conflict**
  (participation in conflicts) and **cutoff** scores, normalized by averages.
* **Product score** `max(gd,eps)*max(gu,eps)` (Achterberg 2007).
* Strong branching **with domain propagation** (Gamrath 2014).
* Gurobi/CPLEX: `VarBranch` (pseudo-reduced cost, pseudo shadow, max inf,
  strong), CPLEX "strong branching" and pseudocost; both default to hybrid
  reliability-style rules (docs).

### 5.5 Node selection, restarts

* Best-estimate with plunging, periodic best-bound (Linderoth & Savelsbergh
  1999; Achterberg 2007).
* **Restarts**: SCIP restarts at the root when >= 2.5% of integer variables
  are fixed (reduced-cost and probing), up to several times; "in-tree
  restarts" driven by tree-size estimation (Anderson, Hendel, Le Bodic &
  Viernickel 2019; Hendel et al. 2022). Gurobi/CPLEX restart at the root as
  well (Achterberg & Wunderling 2013).

### 5.6 Symmetry

* Detection: build a colored graph (columns, rows, coefficients) and compute
  generators with **bliss/nauty/saucy** (McKay & Piperno 2014; Junttila &
  Kaski 2007). Pfetsch & Rehn (2019) is the best computational comparison.
* Handling: **orbital fixing** (Margot 2002/2003; Ostrowski et al. 2011
  orbital branching), **orbitopes** / orbitopal fixing for row-permutation
  symmetries of partitioning/packing matrices (Kaibel & Pfetsch 2008;
  Kaibel, Peinhardt & Pfetsch 2011), **symmetry-breaking inequalities**
  from the Schreier-Sims table (Salvagnin 2018). HiGHS ships symmetry
  detection with orbitopes and orbital fixing (HiGHS release notes / docs,
  `mip_detect_symmetry`); Gurobi (`Symmetry` parameter), CPLEX (`Symmetry`).

### 5.7 Conflict analysis

Achterberg (2007) "Conflict analysis in mixed integer programming"
(implication-graph / 1-UIP conflict clauses from infeasible LPs and
propagation); Witzig, Berthold & Heinz (2017, 2021) dual-proof based (we
have this). Missing for us: **conflict-graph analysis from propagation
infeasibility** (cheap), **bound-exceeding LP conflicts** (from the dual
ray of `c^T x <= cutoff`), conflict pool aging and use as branching score
(hybrid branching).

### 5.8 Primal heuristics

| Heuristic | Source | Notes |
|---|---|---|
| **Feasibility Jump** | Luteberget & Sartor 2023 | LP-free weighted local search on constraint violation; in HiGHS since 1.11 (on by default), very cheap; first solutions quickly on GAP/assignment-like models |
| Fix-and-propagate / "shift-and-propagate" | Berthold & Hendel 2015 | Pre-root, LP-free |
| Local branching | Fischetti & Lodi 2003 | sub-MIP with Hamming-distance constraint |
| RINS, RENS, crossover, DINS, proximity | Danna, Rothberg & Le Pape 2005; Berthold 2014; Fischetti & Monaci 2014 | have RINS/RENS |
| ALNS scheduling of LNS heuristics | Hendel 2022 | bandit-based selection of sub-MIP neighbourhoods |
| Gurobi NoRel | Gurobi docs (`NoRelHeurTime`) | heuristic before root LP |

### 5.9 Parallelism

* **Deterministic parallel B&B** with work units / synchronization points
  (Xpress: Berthold et al. 2018; Gurobi and CPLEX "deterministic" modes;
  CPLEX made deterministic parallel default in 11/12).
* **Racing ramp-up**: different solver settings/seeds solve the root in
  parallel; best root (or tree) wins (Shinano et al., ParaSCIP/FiberSCIP;
  Carvajal et al. 2014; Fischetti, Lodi, Monaci & Salvagnin 2014
  "Exploiting erraticism").
* **Concurrent MIP** (Gurobi `ConcurrentMIP`) - independent searches with
  different seeds sharing incumbents.

### 5.10 Numerics

Klotz & Newman (2013a, 2013b) (CPLEX): coefficient ranges, big-M,
tolerances, cut dynamism; Gurobi numerical guidelines; Gleixner, Steffy &
Wolter (2016) iterative refinement for exact LP verification.

---

## 6. Gap analysis, ranked

Impact scoring: H = likely to fix one of the named benchmark weaknesses by
itself; M = measurable on several; L = general robustness.

| Rank | Gap | We have | Missing | Benchmarks | Impact | Effort |
|---|---|---|---|---|---|---|
| 1 | Implied-free from all rows | aggregator, free col singletons, doubletons with single-row check | multi-row implied bounds, net-nnz fill control, worklist | pds-*, ken-*, irish, cuanza, map10 | **H** (pds-20 1.9x measured) | S |
| 2 | Hypersparse dual internals | hypersparse solves, row-wise PRICE, DSE, BFRT, PAMI | infeasibility list CHUZR, partial reduced-cost update, combined BFRT FTRAN, LU refactor triggers by fill (not count), alternate update (APF) | neos-631710, cuanza, ex9/10, map10, pds | M | M |
| 3 | Network-structure cuts | dicuts, c-MIR with VUB | flow covers (lifted), MCF cut-set c-MIR with network detection (Achterberg & Raack 2010) | n5-3, aflow30a | H | M |
| 4 | Presolve completeness | rules listed in README | parallel rows, dependent equations (sparse LU on equalities), dual-implied-free singletons in inequalities, dominated columns via full implied dual bounds, weakly dominated, forcing columns, sparsify, "empty column" dual, presolve for IPM (dense column split) | irish, all LP relaxations, MIP | H/M | M |
| 5 | Node cuts / cut pool | root rounds only; purged cuts kept for propagation | engine row add/remove, local cuts, global pool reseparation, depth-limited frequency | aflow30a, n5-3, neos17 | H | L |
| 6 | Restarts, node presolve, symmetry | one root restart | multiple restarts, in-tree restart, node probing, orbital fixing/orbitopes | MIP | M | M/L |
| 7 | Heuristics | rounding, diving (fractional), FP, RINS, RENS | Feasibility Jump, fix-and-propagate, local branching, guided/coefficient/vector-length diving, ALNS scheduling | neos-911970, n5-3 | M/H | S-M |
| 8 | Branching | pseudocost + 8 SB candidates at 60 iters, reliability=4 | true reliability (per-direction counts, look-ahead), SB propagation, hybrid inference/conflict score, SB fixings | all MIP | M | S-M |
| 9 | Barrier in race | barrier + crossover, threaded dense updates | race runs barrier with `threads: 1` and only 2 variants (`solve_concurrent` in `src/solve.rs`); no nested dissection; single-threaded tree-level Cholesky | irish, atlanta-ip, ex9/ex10, map10 | H | M |
| 10 | Deterministic parallel / racing | opportunistic shared heap | work-unit determinism, racing ramp-up | variance | L/M | M |
| 11 | Idiot crash / crash basis | slack basis | Idiot (Galabova & Hall 2020), CPLEX-style triangular crash | LPs with structure | L/M | S |
| 12 | PDLP | none | PDHG with restarts + crossover | huge LPs only | L now | M |
| 13 | Conflict analysis variants | dual proofs | propagation conflicts, bound-exceeding proofs | MIP | L/M | S |
| 14 | Cut selection quality | parallelism filter, density policy | efficacy + obj-parallelism + integral support scoring; adaptive | MIP | M | S |

---

## 7. Implementation sketches for the top 10

### 7.1 Implied-free from all rows (rank 1) - `src/presolve.rs`

*Algorithm.* For column `j` with explicit bounds `[l_j, u_j]`, define the
implied interval from row `r`: with `minact_r^{-j}` / `maxact_r^{-j}` the
activity bounds of row `r` without `j` (using **explicit** bounds of the
others), `a_rj x_j in [rl_r - maxact^{-j}, ru_r - minact^{-j}]`. `x_j` is
implied free if `max_r implied_lo_r >= l_j - tol` and
`min_r implied_hi_r <= u_j + tol` (over all live rows `r` of `j`, *including*
rows other than the substitution row). Using only explicit bounds of other
columns makes this safe without dependency tracking; after a substitution
the column has no explicit bounds and no longer appears in any row, so
recomputing on demand stays exact.

*Data structures.* Add to `Work` per-row activity caches
`(minact, maxact, ninf_min, ninf_max)` maintained incrementally on bound or
coefficient change (PaPILO/HiGHS style), so the per-row "activity without
`j`" is O(1) and the implied-free test is `O(|col j|)`. Replace the
full-sweep `pass()` loop with **change worklists** (rows and columns touched
since last visit) - presolve then scales with reductions, not with
`passes * nnz`.

*Fill control.* Candidate score `(|row i|-1)(|col j|-1)` (Markowitz); accept
if net nnz delta `(|row|-1)(|col|-1) - |row| - |col| + 1 - cancellations
<= max_fill` (default ~10, like Gurobi `AggFill`); prefer equations with
small rows, `|a_ij| >= 0.01 max|a_i|` for stability. Process candidates in
increasing score from a heap, re-checking freeness when popped.

*Also apply to:* `implied_free(j)` for free column singletons (already one
row) - unchanged; **doubleton equations** (bounds of the eliminated column
implied by its other rows -> no need to transfer bounds); **dual-implied
free** (below).

*Postsolve.* The existing `Op::Aggregate` (x_j = (b - rest)/a, dual of row
i from x_j's reduced cost = 0) is unchanged because `x_j` is basic/free in
any postsolved optimum. Prototype result in section 2.4.

### 7.2 Hypersparse dual simplex internals (rank 2) - `src/engine.rs`

*Evidence.* neos-631710 (169576 rows, no presolve reductions) takes 14188
dual iterations for us vs 13194 for HiGHS, but 57-78 s vs 23.8 s: the gap
is per-iteration cost. One concrete `O(m)` term: the serial CHUZR in
`Engine::dual_loop` (`for pos in 0..self.m { ... primal_infeasible(head[pos])
... inf*inf / w[pos] }`) scans every basic variable every iteration
(~2.4e9 row visits on neos-631710). Profile first (`cargo flamegraph` on
neos-631710, ex10, map10) to rank CHUZR, PRICE, FTRAN/BTRAN, DSE update
and LU update; then:

* **CHUZR** over a maintained set of primal infeasibilities (dense array of
  `inf^2` plus an index list of non-zeros, Hall & McKinnon 2005), updated
  only on the FTRAN pattern of the entering column and the bound-flip
  columns; select the best of a partial scan of the list (e.g. HiGHS-style
  "hyper-CHUZR": keep the top-k candidates from the previous iteration and
  only re-scan the touched entries), falling back to a full scan when the
  list is dense. `pami_chuzr` already keeps candidate lists - reuse its
  structure for the serial path.
* **Update primal values only on the FTRAN pattern** and fuse the BFRT
  multi-column FTRAN with the column FTRAN (one solve with combined RHS).
* **Refactor trigger** by measured FT growth/time (Huangfu & Hall) rather
  than a fixed count; collect statistics of `fill()` per solve.
* **Devex fallback** for huge `m` where DSE weight FTRAN dominates, or
  initial DSE weights computed lazily.
* Profile neos-631710 / cuanza first: if PRICE dominates, add **partial
  row-wise PRICE** that stops at the BFRT break-point budget.

### 7.3 Network/flow-structure cuts (rank 3) - `src/cuts.rs`

* **Lifted flow covers** (Gu, Nemhauser & Savelsbergh 1999) on single-node
  flow relaxations obtained from rows with VUBs (`FlowNetwork` and VUB
  detection already exist in `variable_bounds`).
* **MCF cut-set c-MIR** (Achterberg & Raack 2010): detect commodities
  (blocks of flow-conservation rows with +-1 columns), arcs (capacity rows
  linking commodity flows with integer capacity variables `y`), build the
  node graph, enumerate cut-sets `S` by shrinking along arcs with small LP
  slack, aggregate the flow-conservation rows of `S` plus the capacity rows
  of arcs in `delta(S)`, and pass the aggregation to the existing c-MIR
  (`mir_try`) with the modular capacity `y` coefficient as divisor
  candidates. n5-3 (network loading with modular capacities 7 / 31 / 255) is
  the textbook case (Bienstock & Günlük 1996; Raack et al. 2011): HiGHS's
  root bound reaches 7720 (opt 8105) against our 5854.
* **Cut loop policy** (`root_cuts` in `src/mip.rs`): we stop after ~10 rounds
  on n5-3 by the 1% gain rule while the bound is still rising by 0.5-1% per
  round; HiGHS keeps 477 cuts in the LP out of 10026 generated. Use a
  stall criterion over 3-5 rounds and a relative cap on LP growth rather than
  a 1% per-round threshold. Also `root_cuts` rebuilds a `Model` and
  `LpData::from_model_scaled` every round - warm-start a persistent engine
  with appended rows (the prerequisite of rank 5) to make more rounds cheap.

### 7.4 Presolve completeness (rank 4) - `src/presolve.rs`

* **Parallel rows**: hash normalized row patterns (as in `duplicate_columns`
  but row-wise; normalize by the largest |a| with sign), then merge sides:
  `[rl, ru] ∩ lambda [rl', ru']`; postsolve splits the dual: assign the dual
  to whichever row's bound is active.
* **Dependent equations**: sparse LU (reuse `src/lu`) on the transpose of
  the equality rows with rook/threshold pivoting under a time budget (HiGHS
  logs a 2 s limit); rows with no pivot are dependent -> check rhs
  consistency, drop, dual 0.
* **Dominated columns via full implied dual bounds**: today
  `dual_bound_domination` derives `y_i` bounds only from column singletons.
  Generalize to dual activity propagation: for each column `j` with
  `u_j = inf`, `c_j - sum a_ij y_i >= 0` is a "dual row"; propagate bounds on
  `y` exactly like primal bound propagation (activity caches over columns),
  2-3 rounds. Then fix columns with `d_j` provably > 0 at `l_j`, and mark
  columns with `d_j` provably >= 0 as **weakly dominated** (bound `u_j` can be
  dropped to infinity, enabling further implied-free substitutions).
* **Dual-implied-free column singleton in inequality**: singleton column in
  `<=` row whose dual sign is fixed by the objective -> row is tight; already
  partly there (inequality turned into equality); extend with implied dual
  bounds.
* **Forcing columns / dominated by implied dual bounds** for HiGHS's
  "Forcing row" counts on irish.
* **Sparsify** (later): for each equality `e` with small support, subtract
  multiples from rows whose support contains `supp(e)` if it cancels >= 1
  non-zero (Chang & McCormick 1993; Achterberg et al. 2020).

### 7.5 Local cuts and a global cut pool (rank 5) - `src/engine.rs`, `src/mip.rs`, `src/cuts.rs`

* *Engine:* support appending rows to `LpData` (row added as a new basic slack
  -> basis stays valid, factor update by a bordered rank-one extension or
  simple refactor) and deleting non-binding rows (slack basic). Today cuts are
  baked into a cloned `Model` in `root_cuts` and the tree has a fixed `m`.
* *Pool:* `CutPool { cuts: Vec<Cut>, hash -> id, age, efficacy stats }` shared
  (RwLock) across workers. At each node with depth `<= 10` or every
  `k`-th node, run separation on the node LP (cheap families first: knapsack
  covers, MIR on original rows, cliques), add violated pool cuts first,
  then newly separated ones; mark which are local (derived with local
  bounds) vs global. Store local cuts in `Path` (the node's subtree
  inherits them, like branching changes). Remove cuts whose slack is basic
  for `N` consecutive LPs.
* *Effort note:* the engine row-add is the critical prerequisite and will
  also enable lazy constraints and conflict rows in the LP.

### 7.6 Restarts, node presolve, symmetry (rank 6) - `src/mip.rs::restart`, `mip_presolve.rs`

*Evidence.* neos-911970: HiGHS reports 15 symmetry generators and its root
log shows several restarts (cut counts reset), solving in 768 nodes; we run
300k+ nodes and end at gap ~1%.

* Allow `restart_depth < 3`; trigger when >= 5% integer columns fixed at the
  root (SCIP uses 2.5%) or when tree-size estimates (Hendel et al. 2022)
  suggest > 100x current nodes after 1000 nodes; carry the cut pool and
  pseudocosts across the restart (today a restart re-solves the model via
  `sub.solve`, losing them).
* Node presolve: probing on the 10 most-fractional binaries every k nodes,
  implication table from `probe()` reused in propagation.
* Symmetry: build the colored bipartite graph (column nodes colored by
  (cost, bounds, type), row nodes by (sides), edge colors by coefficient),
  compute generators with a partition refinement + search-tree automorphism
  routine (implement from McKay & Piperno 2014), detect orbitopes (generators
  that are column-swaps of a 0/1 partitioning matrix), apply orbitopal fixing
  in `Ctx::propagate`; orbital fixing for the rest.

### 7.7 Feasibility Jump + fix-and-propagate (rank 7) - new `src/heur/fj.rs`, called from `mip.rs`

* *FJ* (Luteberget & Sartor 2023): keep integer assignment `x`, row activities,
  row weights `w_i` (start 1). For each variable compute its "jump value"
  (the value minimizing weighted violation of its rows, from the
  piecewise-linear breakpoints of its rows) and score; greedily apply the
  best jump among a sampled set of variables touching violated rows; when
  stuck (no improving jump), increase weights of violated rows. Run before
  the root LP and after it with `x` rounded from the LP; budget by effort
  (non-zeros touched). Data: CSR + CSC (already in `LpData`), per-row
  activity, per-variable cached jump.
* *Fix-and-propagate*: fix integers in order (by LP value / locks), propagate
  with `Ctx::propagate`, backtrack once; solve LP on the remaining
  continuous part.
* *Root sub-MIP right after the cut loop.* HiGHS's best root incumbents on
  n5-3 (8260), aflow30a (1200) and neos-911970 (55.8) all come from sub-MIP
  heuristics ("L" in its log) launched at the end of the root cut loop; our
  first incumbent on n5-3 is 16254. Run RINS/RENS (`Ctx::rins`, `Ctx::rens`)
  once on the final root LP with a node budget before branching, not only
  periodically.
* *Local branching* via the existing `sub_mip` with
  `sum_{j: x*_j=0} x_j + sum_{x*_j=1}(1-x_j) <= k`.

### 7.8 Reliability branching done right (rank 8) - `src/mip.rs::select_branch`, `Pc`

* Keep `RELIABILITY` per direction (`count_down >= eta && count_up >= eta`),
  `eta` 4-8, reduced in deep nodes.
* Order candidates by current pseudocost score (product), strong-branch
  unreliable ones in that order, **stop after `lambda=8` consecutive
  candidates without improving the best score** (look-ahead).
* SB iteration limit `2 * avg node LP iterations`, min 10, max 500 (fixed 60
  today); propagate the child bounds before SB (Gamrath 2014).
* Infeasible SB child -> fix bound at the node (and globally at the root),
  re-solve; both children's bounds -> node lower bound
  `min(z_down, z_up)`.
* Score = pseudocost product + `1e-4 * (inference + conflict + cutoff)`
  (hybrid; Achterberg & Berthold 2009); we already have conflicts and
  propagation counts to feed this.

### 7.9 Concurrent race resources + nested dissection (rank 9) - `src/solve.rs`, `src/ipm/`

* `solve_concurrent` sets `threads: 1` for every variant and uses
  `threads.min(2)` variants. Give barrier `threads - 1` threads (its
  Cholesky can use them), dual simplex 1 thread (or PAMI with 2-4 when m is
  large), and add the third variant (primal or no-presolve dual) only when
  threads >= 6.
* Share presolve: presolve once, race on the reduced model (each variant
  currently presolves independently).
* `src/ipm/amd.rs`: add **nested dissection** ordering (multilevel
  bisection with heavy-edge matching + FM refinement on the graph of `A D A^T`,
  AMD on leaves of size < 200) and pick the ordering with smaller predicted
  fill (symbolic factorization is cheap). Gurobi/CPLEX both do this choice.
* `src/ipm/chol.rs`: **tree parallelism** over independent subtrees of the
  supernodal elimination tree (nested dissection makes it balanced), on top
  of the existing threaded dense updates.
* Crossover: run dual push first when the dual is more degenerate; give
  crossover's final simplex the warm DSE weights (or Devex).

### 7.10 Deterministic parallelism + racing ramp-up (rank 10) - `src/mip.rs`

* Work units = simplex iterations + propagation counts; workers synchronize
  every `W` work units, merge incumbents/pool/pseudocosts in worker-id order
  (Berthold et al. 2018).
* Racing: at the root, 2-4 workers run the root with different LP seeds /
  cut settings for a short budget; keep the best bound tree and share all
  incumbents (Fischetti et al. 2014; Carvajal et al. 2014).

---

## 8. References

LP

* Achterberg T., Bixby R. E., Gu Z., Rothberg E., Weninger D. (2020). *Presolve reductions in mixed integer programming.* INFORMS J. Computing 32(2):473-506. https://doi.org/10.1287/ijoc.2018.0857
* Andersen E. D., Andersen K. D. (1995). *Presolving in linear programming.* Math. Programming 71:221-245. https://doi.org/10.1007/BF01586000
* Andersen E. D., Andersen K. D. (2000). *The MOSEK interior point optimizer for linear programming: an implementation of the homogeneous algorithm.* In High Performance Optimization, Springer. https://doi.org/10.1007/978-1-4757-3216-0_8
* Andersen E. D., Ye Y. (1996). *Combining interior-point and pivoting algorithms for linear programming.* Management Science 42(12). https://doi.org/10.1287/mnsc.42.12.1719
* Applegate D. et al. (2021). *Practical large-scale linear programming using primal-dual hybrid gradient.* NeurIPS. https://arxiv.org/abs/2106.04756
* Bixby R. E. (2002). *Solving real-world linear programs: a decade and more of progress.* Operations Research 50(1):3-15. https://doi.org/10.1287/opre.50.1.3.17780
* Bixby R. E., Saltzman M. J. (1994). *Recovering an optimal LP basis from an interior point solution.* Operations Research Letters 15(4). https://doi.org/10.1016/0167-6377(94)90077-9
* Chang S. F., McCormick S. T. (1993). *A hierarchical algorithm for making sparse matrices sparser.* Math. Programming 56. https://doi.org/10.1007/BF01580899
* Forrest J. J., Goldfarb D. (1992). *Steepest-edge simplex algorithms for linear programming.* Math. Programming 57. https://doi.org/10.1007/BF01581089
* Galabova I. L. (2022). *Presolve, crash and software engineering for HiGHS.* PhD thesis, University of Edinburgh. https://era.ed.ac.uk/handle/1842/39725
* Galabova I. L., Hall J. A. J. (2020). *The "Idiot" crash quadratic penalty algorithm for linear programming and its application to linearizations of quadratic assignment problems.* Optimization Methods and Software 35(3). https://doi.org/10.1080/10556788.2019.1604702
* Gleixner A., Gottwald L., Hoen A. (2023). *PaPILO: A parallel presolving library for integer and linear optimization with multiprecision support.* INFORMS J. Computing 35(6). https://doi.org/10.1287/ijoc.2022.0171
* Gondzio J. (1997). *Presolve analysis of linear programs prior to applying an interior point method.* INFORMS J. Computing 9(1):73-91. https://doi.org/10.1287/ijoc.9.1.73
* Hall J. A. J., McKinnon K. I. M. (2005). *Hyper-sparsity in the revised simplex method and how to exploit it.* Comput. Optim. Appl. 32:259-283. https://doi.org/10.1007/s10589-005-4802-0
* Huangfu Q., Hall J. A. J. (2015). *Novel update techniques for the revised simplex method.* Comput. Optim. Appl. 60:587-608. https://doi.org/10.1007/s10589-014-9689-1
* Huangfu Q., Hall J. A. J. (2018). *Parallelizing the dual revised simplex method.* Math. Programming Computation 10:119-142. https://doi.org/10.1007/s12532-017-0130-5
* Karypis G., Kumar V. (1998). *A fast and high quality multilevel scheme for partitioning irregular graphs.* SIAM J. Sci. Comput. 20(1). https://doi.org/10.1137/S1064827595287997
* Koberstein A. (2005). *The dual simplex method, techniques for a fast and stable implementation.* PhD thesis, Universität Paderborn.
* Koberstein A. (2008). *Progress in the dual simplex algorithm for solving large scale LP problems.* Comput. Optim. Appl. 41. https://doi.org/10.1007/s10589-007-9147-3
* Lu H., Yang J. (2023). *cuPDLP.jl: A GPU implementation of restarted primal-dual hybrid gradient for linear programming.* https://arxiv.org/abs/2311.12180
* Maros I. (2003). *Computational Techniques of the Simplex Method.* Kluwer. https://doi.org/10.1007/978-1-4615-0257-9
* Schork L., Gondzio J. (2020). *Implementation of an interior point method with basis preconditioning.* Math. Programming Computation 12. https://doi.org/10.1007/s12532-020-00181-8
* Suhl U. H., Suhl L. M. (1990). *Computing sparse LU factorizations for large-scale linear programming bases.* ORSA J. Computing 2(4). https://doi.org/10.1287/ijoc.2.4.325
* Elble J. M., Sahinidis N. V. (2012). *Scaling linear optimization problems prior to application of the simplex method.* Comput. Optim. Appl. 52. https://doi.org/10.1007/s10589-011-9420-4

MIP

* Achterberg T. (2007). *Constraint Integer Programming.* PhD thesis, TU Berlin. https://doi.org/10.14279/depositonce-1634
* Achterberg T. (2007). *Conflict analysis in mixed integer programming.* Discrete Optimization 4(1):4-20. https://doi.org/10.1016/j.disopt.2006.10.006
* Achterberg T., Berthold T. (2009). *Hybrid branching.* CPAIOR, LNCS 5547. https://doi.org/10.1007/978-3-642-01929-6_23
* Achterberg T., Koch T., Martin A. (2005). *Branching rules revisited.* Operations Research Letters 33(1):42-54. https://doi.org/10.1016/j.orl.2004.04.002
* Achterberg T., Raack C. (2010). *The MCF-separator: detecting and exploiting multi-commodity flow structures in MIPs.* Math. Programming Computation 2:125-165. https://doi.org/10.1007/s12532-010-0015-3
* Achterberg T., Wunderling R. (2013). *Mixed integer programming: analyzing 12 years of progress.* In Facets of Combinatorial Optimization, Springer. https://doi.org/10.1007/978-3-642-38189-8_18
* Anderson D., Hendel G., Le Bodic P., Viernickel M. (2019). *Clairvoyant restarts in branch-and-bound search using online tree-size estimation.* AAAI. https://doi.org/10.1609/aaai.v33i01.33011427
* Andreello G., Caprara A., Fischetti M. (2007). *Embedding {0,1/2}-cuts in a branch-and-cut framework.* INFORMS J. Computing 19(2). https://doi.org/10.1287/ijoc.1050.0162
* Balas E., Ceria S., Cornuéjols G. (1996). *Mixed 0-1 programming by lift-and-project in a branch-and-cut framework.* Management Science 42(9). https://doi.org/10.1287/mnsc.42.9.1229
* Berthold T. (2014). *RENS: the optimal rounding.* Math. Programming Computation 6. https://doi.org/10.1007/s12532-013-0060-9
* Berthold T., Farmer J., Heinz S., Perregaard M. (2018). *Parallelization of the FICO Xpress-Optimizer.* Optimization Methods and Software 33(3). https://doi.org/10.1080/10556788.2017.1333612
* Berthold T., Hendel G. (2015). *Shift-and-propagate.* J. Heuristics 21. https://doi.org/10.1007/s10732-014-9271-0
* Bienstock D., Günlük O. (1996). *Capacitated network design - polyhedral structure and computation.* INFORMS J. Computing 8(3). https://doi.org/10.1287/ijoc.8.3.243
* Bixby R. E., Fenelon M., Gu Z., Rothberg E., Wunderling R. (2004). *Mixed-integer programming: a progress report.* In The Sharpest Cut, MPS/SIAM, 309-325. https://dblp.org/rec/books/siam/04/BixbyFGRW04
* Carvajal R., Ahmed S., Nemhauser G., Furman K., Goel V., Shao Y. (2014). *Using diversification, communication and parallelism to solve mixed-integer linear programs.* Operations Research Letters 42(2). https://doi.org/10.1016/j.orl.2013.12.012
* Cook W., Dash S., Fukasawa R., Goycoolea M. (2009). *Numerically safe Gomory mixed-integer cuts.* INFORMS J. Computing 21(4). https://doi.org/10.1287/ijoc.1090.0324
* Danna E., Rothberg E., Le Pape C. (2005). *Exploring relaxation induced neighborhoods to improve MIP solutions.* Math. Programming 102. https://doi.org/10.1007/s10107-004-0518-7
* Fischetti M., Lodi A. (2003). *Local branching.* Math. Programming 98. https://doi.org/10.1007/s10107-003-0395-5
* Fischetti M., Lodi A., Monaci M., Salvagnin D., Tramontani A. (2014/2016). *Exploiting erraticism in search.* Operations Research 62(1) (2014). https://doi.org/10.1287/opre.2013.1231
* Gamrath G. (2014). *Improving strong branching by domain propagation.* EURO J. Computational Optimization 2. https://doi.org/10.1007/s13675-014-0021-8
* Gamrath G., Koch T., Martin A., Miltenberger M., Weninger D. (2015). *Progress in presolving for mixed integer programming.* Math. Programming Computation 7:367-398. https://doi.org/10.1007/s12532-015-0083-5
* Gu Z., Nemhauser G. L., Savelsbergh M. W. P. (1998). *Lifted cover inequalities for 0-1 integer programs: computation.* INFORMS J. Computing 10(4). https://doi.org/10.1287/ijoc.10.4.427
* Gu Z., Nemhauser G. L., Savelsbergh M. W. P. (1999). *Lifted flow cover inequalities for mixed 0-1 integer programs.* Math. Programming 85. https://doi.org/10.1007/s101070050047
* Hendel G. (2022). *Adaptive large neighborhood search for mixed integer programming.* Math. Programming Computation 14. https://doi.org/10.1007/s12532-021-00209-7
* Hendel G., Anderson D., Le Bodic P., Pfetsch M. E. (2022). *Estimating the size of branch-and-bound trees.* INFORMS J. Computing 34(2). https://doi.org/10.1287/ijoc.2021.1103
* Junttila T., Kaski P. (2007). *Engineering an efficient canonical labeling tool for large and sparse graphs.* ALENEX. https://doi.org/10.1137/1.9781611972870.13
* Kaibel V., Pfetsch M. E. (2008). *Packing and partitioning orbitopes.* Math. Programming 114. https://doi.org/10.1007/s10107-006-0081-5
* Kaibel V., Peinhardt M., Pfetsch M. E. (2011). *Orbitopal fixing.* Discrete Optimization 8(4). https://doi.org/10.1016/j.disopt.2011.07.001
* Klotz E., Newman A. M. (2013). *Practical guidelines for solving difficult mixed integer linear programs.* Surveys in OR and Management Science 18. https://doi.org/10.1016/j.sorms.2012.12.001 ; and *... difficult linear programs*, same volume, https://doi.org/10.1016/j.sorms.2012.11.001
* Linderoth J. T., Savelsbergh M. W. P. (1999). *A computational study of search strategies for mixed integer programming.* INFORMS J. Computing 11(2). https://doi.org/10.1287/ijoc.11.2.173
* Luteberget B., Sartor G. (2023). *Feasibility Jump: an LP-free Lagrangian MIP heuristic.* Math. Programming Computation 15:365-388. https://doi.org/10.1007/s12532-023-00234-8
* Marchand H., Wolsey L. A. (2001). *Aggregation and mixed integer rounding to solve MIPs.* Operations Research 49(3). https://doi.org/10.1287/opre.49.3.363.11211
* Margot F. (2002). *Pruning by isomorphism in branch-and-cut.* Math. Programming 94. https://doi.org/10.1007/s10107-002-0358-2
* McKay B. D., Piperno A. (2014). *Practical graph isomorphism, II.* J. Symbolic Computation 60. https://doi.org/10.1016/j.jsc.2013.09.003
* Ostrowski J., Linderoth J., Rossi F., Smriglio S. (2011). *Orbital branching.* Math. Programming 126. https://doi.org/10.1007/s10107-009-0273-x
* Pfetsch M. E., Rehn T. (2019). *A computational comparison of symmetry handling methods for mixed integer programs.* Math. Programming Computation 11:37-93. https://doi.org/10.1007/s12532-018-0140-y
* Raack C., Koster A. M. C. A., Orlowski S., Wessäly R. (2011). *On cut-based inequalities for capacitated network design polyhedra.* Networks 57(2). https://doi.org/10.1002/net.20395
* Salvagnin D. (2018). *Symmetry breaking inequalities from the Schreier-Sims table.* CPAIOR. https://doi.org/10.1007/978-3-319-93031-2_37
* Savelsbergh M. W. P. (1994). *Preprocessing and probing techniques for mixed integer programming problems.* ORSA J. Computing 6(4). https://doi.org/10.1287/ijoc.6.4.445
* Turner M., Berthold T., Besançon M., Koch T. (2023). *Cutting plane selection with analytic centers and multiregression.* CPAIOR. https://doi.org/10.1007/978-3-031-33271-5_4
* Wesselmann F., Suhl U. H. (2012). *Implementing cutting plane management and selection techniques.* Tech. report, Univ. Paderborn.
* Witzig J., Berthold T., Heinz S. (2017). *Experiments with conflict analysis in mixed integer programming.* CPAIOR. https://doi.org/10.1007/978-3-319-59776-8_17 ; (2021) *Computational aspects of infeasibility analysis in mixed integer programming.* Math. Programming Computation 13. https://doi.org/10.1007/s12532-021-00202-0

Official documentation (parameters / release notes)

* Gurobi Optimizer Reference Manual, parameters (`Method`, `Presolve`, `Aggregate`, `AggFill`, `PreDual`, `PreDepRow`, `PreSparsify`, `BarOrder`, `Crossover`, `NetworkAlg`, `Symmetry`, `ConcurrentMIP`, `NoRelHeurTime`): https://docs.gurobi.com/projects/optimizer/en/current/reference/parameters.html ; Gurobi 10.0 release notes (network simplex): https://www.gurobi.com/documentation/10.0/refman/detailed_release_notes_10.html ; Gurobi numerical guidelines: https://docs.gurobi.com/projects/optimizer/en/current/concepts/numericguide.html
* IBM ILOG CPLEX Parameters Reference (`LPMethod`, `AggFill`, `DepInd`, `PreDual`, `BarOrder`, `NetFind`, `Symmetry`, `ParallelMode`): https://www.ibm.com/docs/en/icos/latest?topic=cplex-parameters
* HiGHS documentation and options (`presolve_rule_logging`, `presolve_rule_off`, `mip_heuristic_run_feasibility_jump`, `mip_detect_symmetry`): https://ergo-code.github.io/HiGHS/ ; release notes (feasibility jump in 1.11): https://github.com/ERGO-Code/HiGHS/releases
