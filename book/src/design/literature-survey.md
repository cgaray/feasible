# Literature survey: techniques to make feasible faster

*Survey date: 2026-11-03. This is a research-only survey. No solver source code was read: only papers, preprints, theses, release notes, documentation and talk slides.*

## Scope and method

The survey targets the three measured weaknesses:

- **W1, single-thread MIP proving.** Examples: rout (84k nodes vs HiGHS ~3k with the optimal cutoff), aflow30a (root bound 1086 vs 1104.7), neos17, binkar10_1, air05, neos-911970.
- **W2, LP throughput on irish-electricity.** We need 90k vs 52k iterations, and our aggregator removes 1.3k rows vs 4.6k for HiGHS.
- **W3, general large speedups.**

Techniques already in feasible are excluded unless the literature has a substantially stronger variant.

**About the evidence:**
- "Reported evidence" quotes the paper's own numbers.
- SGM means shifted geometric mean.
- "Affected" means instances whose solution path changes.
- Where I could not see a number in the primary source, I say so rather than guess.

**Context from Mittelmann's MIPLIB 2017 benchmark (240 instances, October 2025):**
- As quoted on J. Hall's JuMP-dev 2025 slides: COPT 1.00 (218 solved), HiGHS 6.61 (157), SCIPC 7.02 (145), SCIP 8.83 (128), Cbc 12.0 (107), GLPK 35.9 (23).
- The same slides say HiGHS MIP has had "no performance improvement since Leona [Gottwald] joined FICO" (2022). Only recent additions are flow cover cuts (M. Turner), Feasibility Jump, and a prototype parallel tree search (v1.15).
- So HiGHS's lead over us on proving comes from its 2020–22 core: propagation, conflicts, branching and cut infrastructure. It does not come from exotic new methods.

---

## Ranked top 15

Ranking = (expected impact on W1/W2) / effort. Effort sizes:
- **S:** under about 1 engineer-week.
- **M:** 1–4 weeks.
- **L:** more than 1 month.

| # | Technique | Key paper(s) | Reported evidence | Targets | Effort |
|---|---|---|---|---|---|
| 1 | **Node presolve: adaptive local probing plus full implication/clique propagation at every node** | Achterberg, Bixby, Gu, Rothberg, Weninger, *Presolve Reductions in MIP*, INFORMS JoC 32(2), 2020 (Sec. 8); HiGHS v1.13 release notes ("implications ... applied during bound changes") | Gurobi, ~3,100 models: disabling node presolve entirely → 1.51× slower and 1.65× more nodes in the ≥10 s bracket, 3.12× slower at ≥1000 s, 84 fewer models solved. Node bound strengthening alone: 13% (≥10 s). Local probing alone: 7% (≥10 s), 1.27× time / 1.54× nodes at ≥1000 s, +16 solved. | W1 (rout, binkar10_1, neos17) | S–M: local probing reuses the root probing code with local bounds; needs a work/success controller |
| 2 | **Hybrid branching score: add conflict, inference and cutoff history (plus GMI-efficacy tie-breaker) to pseudocost/reliability** | Achterberg & Berthold, *Hybrid Branching*, CPAIOR 2009; Turner, Berthold, Besançon, Koch, *Branching via cutting plane selection: improving hybrid branching*, MPC (arXiv 2306.06050) | Hybrid vs reliability (SCIP, 2009 slides): time 1.01× (MIPLIB 2003), 1.09× (Cor@l), **1.16× (Cor@l 0/1)**, **1.75× (infeasible)**; nodes 1.15×/1.28×/2.81× on the last three. GMI score: −4% time, −8% nodes on affected MIPLIB 2017. | W1 (rout, air05, binkar10_1) | S: per-variable counters plus a weighted sum |
| 3 | **Cut-based (MIR-resolution) conflict analysis** on top of graph/dual-proof conflicts | Mexi, Serrano, Berthold, Gleixner, Nordström, *Cut-Based Conflict Analysis in MIP*, INFORMS JoC 2025 (doi 10.1287/ijoc.2024.0999; arXiv 2410.15110) | SCIP 9, MIPLIB 2017 × 5 seeds: solved 636→644, time −5% overall, −8% on affected, **−15% on ≥1000 s**, nodes −5% / −7% on affected. Now in SCIP 10. | W1 (proving) | M: needs a reason-constraint store per propagated bound and an MIR routine you already have |
| 4 | **Tree-size-estimate-driven ("clairvoyant") restarts** after 1000+ nodes, keeping pseudocosts, conflicts and global fixings | Anderson, Hendel, Le Bodic, Viernickel, AAAI 2019; Hendel, Anderson, Le Bodic, Pfetsch, *Estimating the Size of B&B Trees*, INFORMS JoC 34(2), 2022 | SCIP 6: −8% time on instances where it restarts, −4% overall, −10% on hard. Best variant −4.1% time / −5.9% nodes vs default. The estimator is within a factor of 3 on average early in search (IJOC). | W1 (rout-like long trees) | S–M: WBE/leaf-frequency estimators are tens of lines; the restart path exists |
| 5 | **Strong branching with domain propagation**, plus SB-derived bound fixing and inference counts | Gamrath, *Improving strong branching by domain propagation*, EURO J. Comput. Optim. 2(3), 2014 | Better dual-bound predictions at almost no extra cost; smaller trees and lower times for full and hybrid strong branching. I did not see the exact percentages: check §6 of the paper. | W1 | S |
| 6 | **Model-based branching score (ratio / SVTS) instead of the product score** for large trees | Le Bodic & Nemhauser, Math. Prog. 166, 2017; Anderson, Le Bodic, Morgan, Math. Prog. (online 2020) | SCIP 6, MIPLIB 2017 large-tree instances: **11% geometric-mean reduction in both time and nodes**. | W1 (rout) | S: closed-form/root-finding score; fall back to the product when the estimated depth is ≤10 |
| 7 | **Probabilistic lookahead strong branching** (dynamic stop rule) | Mexi, Shamsi, Besançon, Le Bodic, CPAIOR 2024 best student paper (arXiv 2312.07041); default in SCIP 10 | MIPLIB 2017 × 5 seeds: +10 solved. On hard affected instances −8% time / −9% nodes; overall −1–2%. SB stops early in 20% of calls. | W1 (SB budget) | S |
| 8 | **LP/MIP aggregator upgrade: implied-free column substitution with Markowitz/fill control, generalized doubletons, non-zero cancellation (sparsify)** | Achterberg et al. 2020 (Secs 4.5, 5.3); Gemander et al., EURO J. Comput. Optim. 8, 2020; Chang & McCormick, Math. Prog. 56, 1992; Galabova PhD thesis, Edinburgh 2023 | Gurobi: disabling implied-free substitution → **1.42× slower (≥10 s), 1.98× at ≥1000 s, +51 time-outs**. Non-zero cancellation: 5% overall, 9% on affected, 1.22× at ≥1000 s. HiGHS LP presolve (thesis-era version): SGM 1.35× on 74 Mittelmann-type LPs. | **W2 (irish-electricity)**, also W1 | M |
| 9 | **Lifted flow cover cuts (GNS sequence-independent lifting) on c-MIR aggregations, plus implied-bound cuts; check MCF network detection** | Gu, Nemhauser, Savelsbergh, Math. Prog. 85, 1999; Louveaux & Wolsey, 4OR 1, 2003; Achterberg & Raack, MPC 2, 2010; HiGHS team (Turner) added flow covers in 2025 | MCF separator: about **2× speedup on network-design MIPs**, −18% time on the ~10% of general instances with embedded networks. No public number for flow covers alone, but HiGHS added them only after it already had c-MIR. | W1 (aflow30a root gap, fixed-charge models) | M |
| 10 | **MIP presolve additions: singleton column stuffing, clique merging, two-row/two-column hashing reductions** | Gamrath, Koch, Martin, Miltenberger, Weninger, MPC 7, 2015; Achterberg et al. 2020 (§5.5); Gemander et al. 2020; HiGHS v1.13 release notes (stuffing) | Gamrath et al.: 20% on affected MIPLIB instances, about 2× on supply-chain models. Gurobi clique merging: 28% on 678 affected, 14% overall time, 8% nodes. | W1 (air05 set partitioning, binkar10_1) | S–M |
| 11 | **Deterministic parallel B&B with racing ramp-up and solution/bound exchange** | Berthold, Farmer, Heinz, Perregaard, OMS 33(3), 2018; Ralphs, Shinano, Berthold, Koch (Handbook of Parallel Constraint Reasoning, 2018); Mexi & Rehfeldt, *Race, Exchange, Improve*, arXiv 2609.05954 (2026) | Xpress: near-linear scaling with deterministic, partly thread-independent paths. ReXi: **>5× primal integral on 10 threads vs sequential SCIP**; competitive with the average of three commercial solvers on MIPFEAS (600 s). | W3; wall-clock W1 | L |
| 12 | **Pseudocost reliability from sample variance (relative-error / t-test)** | Hendel, CPAIOR 2015 | Implemented in SCIP. I could not see the numbers: treat as unquantified. | W1 | S |
| 13 | **Regularized IPM with augmented-system / normal-equation choice and multifrontal LDLᵀ (HiPO)** | Zanetti & Gondzio, arXiv 2508.04370 (2025); HiGHS v1.12–1.15 release notes | Beats IPX on three test collections (abstract). Hall's slides claim **"up to 6× faster on LPs from energy systems"** (talk claim, not a peer-reviewed number). | W2 (energy LPs via the concurrent race) | L |
| 14 | **PDLP upgrades: reflected Halpern (r²HPDHG), PID primal-weight control, new restart criterion, feasibility polishing** | Lu & Yang, arXiv 2407.16144 (2024); Lu, Peng, Yang, *cuPDLPx*, arXiv 2507.14051 (2025); Applegate et al., arXiv 2501.07018 (2025); Chen et al., *HPR-LP*, arXiv 2408.12179 | cuPDLPx vs cuPDLP (GPU): 2.5–5× on MIPLIB relaxations, 3–6.8× on Mittelmann. HPR-LP: 2.39–5.70× SGM10 vs PDLP at 1e-8. These are GPU numbers; the algorithmic gains should partly transfer to CPU. | W3 | S |
| 15 | **Precision boosting combined with LP iterative refinement for the exact LP** | Eifler, Nicolas-Thouvenin, Gleixner, INFORMS JoC 37(4), 2025 (arXiv 2311.08037) | Solves more instances than pure iterative refinement and is faster than pure boosting. Exact LP failures inside exact branch-and-cut dropped to zero. Default in SoPlex 7. | Exact LP (in progress) | M |

**Why this order:**
- Items 1–7 all attack the proving gap on rout-type instances, where root bounds already match. That leaves four levers: node bound tightening (1, 3), branching quality (2, 5, 6, 7), and search control (4).
- Your negative results ("more strong branching", "keep all root cuts") are consistent with this reading: HiGHS's advantage is not more SB but better use of the information SB, conflicts and propagation already generate.
- Items 8–10 are presolve and cuts aimed at specific instances.
- Items 11–15 are large-effort or off-weakness.

---

## Implementation sketches

### 1. Node presolve: local probing plus implication propagation

**Implication propagation**

1. Maintain a global **implication store**:
   - Clique table: you already have cliques.
   - Variable-bound implications, `x_j = 1 ⇒ y ≤ u'` and `x_j = 0 ⇒ y ≥ l'`. Collect them from root probing, VUB/VLB rows and SB/propagation inferences.
2. In node propagation, after every bound change on a binary, push its implications onto the propagation queue along with the activity-based row propagation.
3. HiGHS v1.13 notes that it started "applying implications gathered by the MIP solver during bound changes". This is cheap with CSR-like adjacency arrays per literal.

**Local probing (Gurobi §8.5)**

1. Track the work ratio `w` (local-probing work / total work) and the success ratio `s` (fraction of probing calls that cut off the node LP solution).
2. If `s ≥ 2w`, probe the fractional binaries and integers of the node LP:
   - For integers, use `x ≤ ⌊x̃⌋` and `x ≥ ⌊x̃⌋+1`.
   - Use local bounds; the results are valid in the subtree.
3. If `w < 0.005` or `s ≥ 10w`, also probe integral-valued variables.
4. Run probing after the node LP; re-solve the LP if probing cut it off.
5. Bound strengthening plus conflict propagation should loop up to 5 rounds before the LP (Gurobi's limit).
6. Also record the "implied bounds from rounding up/down" counts as a branching tie-breaker. This feeds item 2.

**Notes**
- Gurobi found *global* probing at nodes to be neutral (1.00×), so do not bother with that part.
- **Diagnostic first:** on rout with the optimal cutoff, log nodes pruned by infeasibility vs by bound, and the average number of bound changes per node from propagation. Then compare with HiGHS's reported node counts.

### 2. Hybrid branching score

**Per-variable, per-direction counters**

- Pseudocost (have).
- **Inference:** the average number of bound changes caused by branching on the variable.
- **Cutoff:** the fraction of branchings in that direction that gave an infeasible child.
- **Conflict (VSIDS-like):** score += 1 each time the variable appears in a new conflict, with exponential decay of about 0.95–0.98 per conflict batch.
- **Conflict length:** the average size of the conflicts containing the variable.

**Combining them**

1. Normalize each criterion by its average over variables `s̄`.
2. Squash with `f(x) = x/(x+1)`.
3. Combine as `score_dir = 1·f(ps/ps̄) + 1e-2·f(vsids) + 1e-3·f(conflen) + 1e-4·f(infer) + 1e-4·f(cutoff)`. These are the weights from the 2009 slides.
4. Final score: `max(s−, 1e-6) · max(s+, 1e-6)`.

**Additions**

- Turner et al. add a tie-breaker weight of 1e-5 × the last normalized GMI efficacy of the tableau row of `x_j`. Normalize by the maximum efficacy in the separation round. You already generate GMI, so this is nearly free.
- Use inference/cutoff to initialize unreliable variables before SB on pure 0/1 problems such as air05.

### 3. Cut-based conflict analysis (Mexi et al. 2025)

**Algorithm**

1. When a node is infeasible, start with the conflict constraint `C`:
   - the dual proof (Farkas) row you already compute, or
   - the propagation row that detected infeasibility.
2. Walk the bound-change trail backwards. For each bound change on a variable in `C` that was implied by a propagation, fetch its **reason constraint** `R`: the linear row that propagated it. Store the row id at propagation time.
3. **Reduce `R`** so that it still propagates the bound with slack 0:
   - weaken non-tight variables, using complementation as recommended in the paper;
   - apply MIR/coefficient tightening ("cMIR-CA").
4. **Resolve:** take the linear combination of `C` and reduced `R` that eliminates the variable. The result must stay infeasible under the remaining local bounds.
5. Continue until the first unique implication point or a decision variable.
6. Add the result as a global conflict row used for propagation; you already have a pool.

**Implementation details from the paper**

- The method was built in SCIP 9.0 and evaluated on MIPLIB 2017 × 5 seeds (2 h limit, single thread).
- It is single-sweep weakening plus one cut per iteration.
- Fall back to graph-based conflicts if resolution fails (about 19% of calls, mostly general integers).
- Limit conflict length: without a limit there was a 4–5% slowdown.
- Gurobi keeps at most 100 conflicts per thread and evicts by age of last use. That is a good starting pool policy.

### 4. Clairvoyant restarts

1. **Track progress.** Maintain the tree weight `W = Σ_{leaves} 2^{-depth}`, which goes to 1 at completion. Also track the gap and leaf frequency.
2. **Estimate the remaining nodes.** For example, use the weighted backtrack estimator (WBE), or double-exponential smoothing of `W` (α = β = 0.15). Alternatively use a window of 100 leaves with velocity/acceleration.
3. **Restart rule** (paper parameters): at step `k`, restart if `γ·r_k < r̂(k)` with γ = 100.
   - The rule must hold for 50 consecutive leaves.
   - Do not consider restarting before 1000 leaves.
   - So only trees with an estimated size of at least 1e5 restart.
   - Restart at most once.
4. **On restart:**
   - Keep pseudocosts, inference/conflict histories, the conflict pool, global bound changes, the incumbent and the cut pool.
   - Re-run presolve (including probing) with global fixings from reduced-cost fixing.
5. **Side benefit:** the same estimator gives users a progress bar. IJOC 2022 found a random forest over all measures to be best, but the simple estimators drive restarts fine. No training is needed.

### 5. Strong branching with propagation

1. After fixing the SB bound for a candidate, run the node domain propagation (including implications from item 1) before solving the SB LP.
2. If propagation proves a child infeasible, fix the variable in the other direction locally. This costs no LP.
3. If both children agree on a bound for some other variable, apply the weaker of the two as a local bound.
4. Count the propagated bound changes and feed them to the inference score in item 2.
5. Gamrath reports better gain prediction "at almost no additional cost", because propagation also warm-starts the SB LP with tighter bounds.

### 6. Ratio / SVTS scoring

1. For a candidate with down/up gains `(l, r)` (pseudocost or SB) and the current gap `G`, compute the ratio `φ`. It is the unique root > 1 of `x^r − x^{r−l} − 1 = 0` (assuming `l ≤ r`). Find it by bisection or Laguerre on a monotone function.
2. Pick the variable with the smallest `φ`.
3. Use SVTS (the exact single-variable tree size `t(G)`) when `⌈G/r⌉ ≤ D` with D = 100.
4. Use the product score when the estimated height `⌊G/l⌋ ≤ 10`.
5. Note the caveat: Morgan & Le Bodic later showed one proposition of the 2017 paper is false. The scoring still works empirically, as the 2020 Math. Prog. paper shows.
6. Only turn this on when the tree is "large", for example after 1000 nodes or when item 4's estimate exceeds 1e4.

### 7. Probabilistic lookahead strong branching

1. Keep the existing lookahead `L` (SCIP default 9, scaled by `1 + c_uninit/c_all`).
2. After each SB candidate:
   - compute `g_j = sqrt((Δ⁻+ε)(Δ⁺+ε)) − ε`;
   - update a fitted distribution of gains (the paper prefers a mixed Pareto over the exponential).
3. Once the best has not changed for `φ·L_max` candidates (φ = 0.6) and there are enough nonzero samples:
   - compute the expected tree size if SB stops now versus after one more candidate (eq. (1): `E[t_{i+1}] = Σ_d (2^{d+1}−1)p_d + 2(i+1)`);
   - stop if there is no expected gain.
4. Keep the SB iteration cap.

### 8. Aggregator / sparsify for irish-electricity (W2)

**Step 0: diagnose by rule**

Run the HiGHS binary (running is fine; reading the code is not) with presolve logging. Compare per-rule reduction counts with ours to see whether the 3.3k missing rows come from:
- doubleton equations whose column is not a singleton;
- column singletons in doubleton *inequalities*;
- implied-free columns that need dual/primal implied bounds;
- forcing/dominated rows.

**Implied-free substitution (Achterberg et al. §4.5)**

1. Compute the implied bounds of `x_j` from the rows *without* its own bounds, using the existing activity bounds.
2. If `[l̄, ū] ⊆ [l, u]`, then `x_j` is implied free. For any equation row `i` containing it, substitute `x_j := (b_i − A_iS x_S)/a_ij`.
3. Guards:
   - `|a_ij| ≥ 0.01·max_r|a_rj|` or `|a_ij| ≥ 0.01·max_k|a_ik|` (a Markowitz-type tolerance; raise it to 0.5–0.9 in a numerics-focus mode);
   - an estimated fill-in limit;
   - process candidates in increasing order of (row length − 1)·(column length − 1).
4. Postsolve: the primal value comes from the row; the dual of row `i` is `c_j/a_ij` adjusted.
5. Gurobi calls this the single most important single-column reduction.

**Doubleton equations** `a x + b y = c` with *any* column length: substitute out the variable with the smaller column. Transfer bounds; if the substituted variable's bounds become tighter than implied, keep a row. Use the same fill guard.

**Non-zero cancellation (§5.3)**

1. For each equation `q`, scan rows `r` sharing a large common support.
2. If `s·A_qS = A_rS` on |S| columns and `|S| > |U|` (U = columns of q not in r), replace `r ← r − s·q`.
3. Reject `|s| > 1000`.
4. Use the hashing pairing of Gemander et al. (hash on pairs of column indices with coefficient ratios) to avoid quadratic scans.
5. Use a work limit.

**Iteration count**

After presolve parity, re-measure the iteration counts. If the 90k vs 52k gap persists, look at cost-perturbation magnitude and the dual phase-1 approach. Koberstein's 2005 thesis is the standard open reference. I found no 2020+ paper with a substantially better serial dual simplex technique.

### 9. Flow covers and MCF (aflow30a)

**Lifted flow covers**

1. Reuse the c-MIR path aggregation. For each aggregated row, after VUB/VLB substitution, build the single-node flow set:
   `Σ_{N+} y_j − Σ_{N−} y_j ≤ b`, with `0 ≤ y_j ≤ u_j x_j` and `x_j` binary.
2. Find a cover `(C+, C−)` with excess `λ > 0` by a knapsack heuristic on LP values.
3. Build the flow cover inequality and lift the non-cover variables with the GNS sequence-independent superadditive lifting function. Gu et al. give the closed-form piecewise function.
4. Louveaux & Wolsey show the equivalent MIR-plus-superadditive-lifting route. This can share code with c-MIR.

**MCF check**

- Verify that your "cut-set MIR" includes Achterberg & Raack's network detection: commodity blocks, capacity arcs, node aggregation over connected components of the network's cut.
- aflow30a is a fixed-charge single-commodity network, which is their target class.

**Implied-bound cuts**

- `y ≤ u'·x` from the implication store (item 1), separated when violated.

**Measure** the root gap closed on aflow30a against HiGHS's 1104.7 before and after each addition.

### 10. MIP presolve additions

**Singleton column stuffing (Gamrath et al. 2015)**

- For a row with several continuous singleton columns, sort them by `c_j/a_ij`.
- "Stuff" them to bounds in that order: the dual argument fixes all except at most one.

**Clique merging (Achterberg et al. §5.5)**

- Greedily extend set-packing rows to maximal cliques using the clique table.
- Delete the rows that are dominated.
- This matters for air05-type set partitioning: Gurobi measured 14% overall.

**Two-row bound tightening and two-column dominance via hash pairing (Gemander et al.)**

**Small pure-binary rows:** HiGHS 1.13 enumerates solutions of pure-binary rows with up to 8 variables before probing.

### 11. Deterministic parallel search

1. **Ramp-up:** racing. Launch k workers on the root subtree with different seeds and settings (branching, cut aggressiveness, LP pricing). Keep the best tree, or share incumbents and global bounds.
2. **Then deterministic work sharing.** Workers process node batches between synchronization points measured in deterministic work units (for example LP iterations plus propagation counts), not wall time. At a sync point, merge pseudocosts, conflicts and the incumbent in a fixed thread order. This follows the Xpress "partial information" design.
3. **Exchange scheme (ReXi):** exchange solutions and variable bounds without a coordinator thread. Dedicate threads to primal heuristics.
4. Note HiGHS's own experience (Hall, 2025): parallel tree search was "not as oven-ready as expected" and a non-deterministic MIP race was "horrible". Start with deterministic racing ramp-up, which is the cheapest win.

### 12. Variance-based pseudocost reliability

- Per variable and direction, keep the count, mean and M2 (Welford) of unit gains.
- Treat the variable as reliable when the relative half-width of the 95% CI is below a threshold, for example 0.5, *or* count ≥ η_rel.
- Optionally prune SB candidates whose upper confidence bound cannot beat the best reliable candidate (Welch t-test).

### 13. Augmented-system regularized IPM

**Linear algebra**

- Choose per problem between the normal equations `AΘAᵀ` and the augmented system `[−Θ⁻¹ Aᵀ; A δ]`. Prefer the augmented system with dense columns or when the `AΘAᵀ` fill is large.
- Use primal/dual proximal regularization (ρ, δ about 1e-8–1e-10) to make the quasi-definite LDLᵀ static-pivot stable.
- Factorize with multifrontal (or supernodal) dense kernels, BLAS-3, and parallelism over the elimination tree.
- HiPO uses METIS ordering; your AMD may be weaker on large energy models, so an ND ordering is a sub-item.

**Value:** worth it only if the concurrent barrier arm is what wins on irish-electricity-like LPs. Measure first.

### 14. PDLP upgrades (CPU)

- **Reflection:** in Halpern, use `z_{k+1} = ((k+1)/(k+2))·(2T(z_k) − z_k) + (1/(k+2))·z_0`.
- **Restart** on the fixed-point residual `‖z − T(z)‖` with sufficient-decay, necessary-decay-plus-no-progress, and artificial thresholds (cuPDLPx: 0.2 / 0.8 / 0.36).
- **Primal weight:** update ω by a PID controller on `log(‖Δx‖/‖Δy‖)`.
- **Feasibility polishing:** alternately solve primal-feasibility and dual-feasibility problems (zero objective) started from the current iterate. This gives tight feasibility with a loose gap, which suits MIP heuristics and crossover warm starts.

### 15. Precision boosting plus iterative refinement

- **Outer loop:** if the floating-point LP solve or a refinement step fails (singular basis, stalled residual), re-solve at higher precision (double-double, then quad, then MPFR).
- **Inner loop:** iterative refinement at the current precision, warm-starting from the last basis.
- **Final step:** rational verification of the basis with an exact LU, only once at the end.

---

## Considered and rejected

| Technique | Reason |
|---|---|
| GNN imitation of strong branching (Gasse et al., NeurIPS 2019) and similar learned branching | Needs per-family training data; generalization to heterogeneous MIPLIB is weak; adds an ML runtime dependency. The hybrid and model-based scores (items 2, 6, 7) capture much of the signal without training. |
| Learned cut selection, e.g. HEM (Wang et al., ICLR 2023) | RL training per distribution; evidence is mostly on synthetic and homogeneous sets. |
| Ensemble / analytic-centre cut selection (SCIP 9; Turner et al., CPAIOR 2023) | SCIP 9 reports the ensemble selector gave "no general improvement over the default", so it is not the default. Analytic centres reduce nodes but need extra barrier solves. You already measured "keep all root cuts" with little effect, which suggests selection is not the bottleneck. |
| Lagromory separator (SCIP 9) | The SCIP 9 report says it gave no overall improvement; off by default. |
| Implied-integer detection via network submatrices (SCIP 10) | SCIP 10 reports about neutral solve time despite finding 18.8% of variables implied-integral. |
| Globally valid probing at tree nodes | Gurobi measured 1.00× (neutral). Local probing (item 1) is the useful variant. |
| Sparsity-driven (lasso) aggregation for cuts (Xu, Mexi, Bestuzheva, arXiv 2502.01192) | Helps only on harder instances and slows easier ones. Revisit after item 9. |
| GPU-only methods: cuPDLP/cuPDLPx on GPU, cuOpt GPU heuristics, GPU domain propagation (Šofranac et al., Parallel Computing 2022, 10–20× on large instances) | Not portable for a pure-Rust CPU-first solver. Their algorithmic content is in item 14. Note that cuOpt's MIP (release notes 25.10–26.02) itself moved to CPU B&B, CPU Feasibility Jump, RINS and reliability branching. |
| PDLP inside B&B as the node LP solver; Scylla (Mexi et al., OR Proceedings 2023) | Scylla roughly matches the feasibility pump (2270 vs 2268 instances with a feasible solution) and is slower on easy LPs. FOM node LPs lack warm-start bases and the accuracy needed for cuts. The primal side is not your weakness. |
| New LU update schemes (Huangfu & Hall, COAP 2015: APF/MPF, multiple FT) | Their benefit is for PAMI/parallel dual simplex. Serially, Forrest–Tomlin remains about the best, so the gain over your current FT is small. |
| Kernel search / decomposition kernel search (SCIP 10) | Off by default in SCIP; primal-side only. |
| Random-forest tree-size estimator (Hendel et al. 2022) | The model is trained offline on MIPLIB/Coral; it generalizes but adds a model artifact. Simple estimators suffice for restarts (item 4). |

---

## References

All entries were checked to exist via publisher, arXiv, DBLP or institutional repository pages during this survey. Numbers quoted above come from the primary source unless marked "talk claim" or "not seen".

1. T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger. Presolve Reductions in Mixed Integer Programming. *INFORMS J. Comput.* 32(2):473–506, 2020. https://doi.org/10.1287/ijoc.2018.0857 (preprint: http://nbn-resolving.de/urn:nbn:de:0297-zib-60370)
2. T. Achterberg, T. Berthold. Hybrid Branching. CPAIOR 2009, LNCS 5547:309–311. https://doi.org/10.1007/978-3-642-01929-6_23 (slides with results: https://www.zib.de/userpage/berthold/hybrid_branching.pdf)
3. M. Turner, T. Berthold, M. Besançon, T. Koch. Branching via Cutting Plane Selection: Improving Hybrid Branching. Math. Prog. Comput. arXiv: https://arxiv.org/abs/2306.06050
4. G. Mexi, F. Serrano, T. Berthold, A. Gleixner, J. Nordström. Cut-Based Conflict Analysis in Mixed Integer Programming. *INFORMS J. Comput.*, 2025. https://doi.org/10.1287/ijoc.2024.0999 ; arXiv: https://arxiv.org/abs/2410.15110
5. G. Mexi, T. Berthold, A. Gleixner, J. Nordström. Improving Conflict Analysis in MIP Solvers by Pseudo-Boolean Reasoning. CP 2023. https://arxiv.org/abs/2307.14166
6. D. Anderson, G. Hendel, P. Le Bodic, M. Viernickel. Clairvoyant Restarts in Branch-and-Bound Search Using Online Tree-Size Estimation. AAAI 2019. https://doi.org/10.1609/aaai.v33i01.33011427 (preprint: https://optimization-online.org/2019/02/7095/)
7. G. Hendel, D. Anderson, P. Le Bodic, M. E. Pfetsch. Estimating the Size of Branch-and-Bound Trees. *INFORMS J. Comput.* 34(2):934–952, 2022. https://doi.org/10.1287/ijoc.2021.1103
8. G. Gamrath. Improving strong branching by domain propagation. *EURO J. Comput. Optim.* 2(3):99–122, 2014. https://doi.org/10.1007/s13675-014-0021-8
9. P. Le Bodic, G. Nemhauser. An abstract model for branching and its application to mixed integer programming. *Math. Prog.* 166:369–405, 2017. https://doi.org/10.1007/s10107-016-1101-8 ; arXiv: https://arxiv.org/abs/1511.01818
10. D. Anderson, P. Le Bodic, K. Morgan. Further results on an abstract model for branching and its application to mixed integer programming. *Math. Prog.* (online 2020). https://doi.org/10.1007/s10107-020-01556-4 ; arXiv: https://arxiv.org/abs/1909.01472
11. G. Mexi, S. Shamsi, M. Besançon, P. Le Bodic. Probabilistic Lookahead Strong Branching via a Stochastic Abstract Branching Model. CPAIOR 2024 (best student paper). https://arxiv.org/abs/2312.07041
12. G. Gamrath, T. Koch, A. Martin, M. Miltenberger, D. Weninger. Progress in presolving for mixed integer programming. *Math. Prog. Comput.* 7(4):367–398, 2015. https://doi.org/10.1007/s12532-015-0083-5
13. P. Gemander, W.-K. Chen, D. Weninger, L. Gottwald, A. Gleixner, A. Martin. Two-row and two-column mixed-integer presolve using hashing-based pairing methods. *EURO J. Comput. Optim.* 8(3–4):205–240, 2020. https://doi.org/10.1007/s13675-020-00129-6
14. S. F. Chang, S. T. McCormick. A hierarchical algorithm for making sparse matrices sparser. *Math. Prog.* 56:1–30, 1992. https://doi.org/10.1007/BF01580890 (cited via ref. 1; DOI from memory, please double-check)
15. E. D. Andersen, K. D. Andersen. Presolving in linear programming. *Math. Prog.* 71:221–245, 1995. https://doi.org/10.1007/BF01586000
16. I. Galabova. Presolve, crash and software engineering for HiGHS. PhD thesis, University of Edinburgh, 2023. https://era.ed.ac.uk/handle/1842/39725
17. A. Gleixner, L. Gottwald, A. Hoen. PaPILO: A Parallel Presolving Library for Integer and Linear Optimization with Multiprecision Support. *INFORMS J. Comput.* 35(6):1329–1341, 2023. https://doi.org/10.1287/ijoc.2022.0171 ; arXiv: https://arxiv.org/abs/2206.10709
18. Z. Gu, G. L. Nemhauser, M. W. P. Savelsbergh. Lifted flow cover inequalities for mixed 0-1 integer programs. *Math. Prog.* 85(3):439–467, 1999. https://doi.org/10.1007/s101070050067
19. Q. Louveaux, L. A. Wolsey. Lifting, superadditivity, mixed integer rounding and single node flow sets revisited. *4OR* 1(3):173–207, 2003; republished in *Ann. Oper. Res.* 153:47–77, 2007. https://doi.org/10.1007/s10479-007-0171-7
20. H. Marchand, L. A. Wolsey. Aggregation and mixed integer rounding to solve MIPs. *Oper. Res.* 49(3):363–371, 2001. https://doi.org/10.1287/opre.49.3.363.11211 (DOI from memory, please double-check)
21. T. Achterberg, C. Raack. The MCF-separator: detecting and exploiting multi-commodity flow structures in MIPs. *Math. Prog. Comput.* 2(2):125–165, 2010. https://doi.org/10.1007/s12532-010-0015-3
22. S. S. Brito, H. G. Santos. Preprocessing and cutting planes with conflict graphs. *Comput. Oper. Res.* 128:105176, 2021. https://doi.org/10.1016/j.cor.2020.105176 ; arXiv: https://arxiv.org/abs/1909.07780
23. T. Berthold, J. Farmer, S. Heinz, M. Perregaard. Parallelization of the FICO Xpress-Optimizer. *Optim. Methods Softw.* 33(3):518–529, 2018. https://doi.org/10.1080/10556788.2017.1333612
24. T. Ralphs, Y. Shinano, T. Berthold, T. Koch. Parallel Solvers for Mixed Integer Linear Optimization. In *Handbook of Parallel Constraint Reasoning*, Springer, 2018, 283–336. https://doi.org/10.1007/978-3-319-63516-3 (preprint: https://optimization-online.org/2017/05/5993/)
25. Y. Shinano, T. Achterberg, T. Berthold, S. Heinz, T. Koch, M. Winkler. Solving Open MIP Instances with ParaSCIP on Supercomputers Using up to 80,000 Cores. IPDPS 2016. https://doi.org/10.1109/IPDPS.2016.56
26. G. Mexi, D. Rehfeldt. Race, Exchange, Improve: Finding high-quality MIP solutions quickly. arXiv 2609.05954, 2026. https://arxiv.org/abs/2609.05954
27. G. Hendel. Enhancing MIP Branching Decisions by Using the Sample Variance of Pseudo Costs. CPAIOR 2015, LNCS 9075:199–214. https://doi.org/10.1007/978-3-319-18008-3_14
28. F. Zanetti, J. Gondzio. A factorisation-based regularised interior point method using the augmented system. arXiv 2508.04370, 2025. https://arxiv.org/abs/2508.04370
29. H. Lu, J. Yang. Restarted Halpern PDHG for Linear Programming. arXiv 2407.16144, 2024. https://arxiv.org/abs/2407.16144
30. H. Lu, Z. Peng, J. Yang. cuPDLPx: A Further Enhanced GPU-Based First-Order Solver for Linear Programming. arXiv 2507.14051, 2025. https://arxiv.org/abs/2507.14051
31. H. Lu, J. Yang. cuPDLP.jl: A GPU Implementation of Restarted Primal-Dual Hybrid Gradient for Linear Programming in Julia. *Oper. Res.* 73(6), 2025. https://doi.org/10.1287/opre.2024.1069 ; arXiv: https://arxiv.org/abs/2311.12180
32. D. Applegate, M. Díaz, O. Hinder, H. Lu, M. Lubin, B. O'Donoghue, W. Schudy. PDLP: A Practical First-Order Method for Large-Scale Linear Programming. arXiv 2501.07018, 2025. https://arxiv.org/abs/2501.07018
33. K. Chen, D. Sun, Y. Yuan, G. Zhang, X. Zhao. HPR-LP: An implementation of an HPR method for solving linear programming. arXiv 2408.12179, 2024. https://arxiv.org/abs/2408.12179
34. L. Eifler, J. Nicolas-Thouvenin, A. Gleixner. Combining Precision Boosting with LP Iterative Refinement for Exact Linear Optimization. *INFORMS J. Comput.* 37(4):933–944, 2025. https://arxiv.org/abs/2311.08037
35. Q. Huangfu, J. A. J. Hall. Novel update techniques for the revised simplex method. *Comput. Optim. Appl.* 60(3):587–608, 2015. https://doi.org/10.1007/s10589-014-9689-1
36. Q. Huangfu, J. A. J. Hall. Parallelizing the dual revised simplex method. *Math. Prog. Comput.* 10(1):119–142, 2018. https://doi.org/10.1007/s12532-017-0130-5
37. I. L. Galabova, J. A. J. Hall. The 'Idiot' crash quadratic penalty algorithm for linear programming and its application to linearizations of quadratic assignment problems. *Optim. Methods Softw.* 35(3):488–501, 2020. https://doi.org/10.1080/10556788.2019.1604702
38. G. Gamrath, T. Berthold, D. Salvagnin. An exploratory computational analysis of dual degeneracy in mixed-integer programming. *EURO J. Comput. Optim.* 8:241–261, 2020. https://doi.org/10.1007/s13675-020-00130-z
39. S. Bolusani et al. The SCIP Optimization Suite 9.0. arXiv 2402.17702, 2024. https://arxiv.org/abs/2402.17702
40. C. Hojny et al. The SCIP Optimization Suite 10.0. arXiv 2511.18580, 2025. https://arxiv.org/abs/2511.18580
41. T. Achterberg, R. Wunderling. Mixed Integer Programming: Analyzing 12 Years of Progress. In *Facets of Combinatorial Optimization*, Springer, 2013, 449–481. https://doi.org/10.1007/978-3-642-38189-8_18
42. A. Gleixner et al. MIPLIB 2017: data-driven compilation of the 6th mixed-integer programming library. *Math. Prog. Comput.* 13:443–490, 2021. https://doi.org/10.1007/s12532-020-00194-3
43. M. Gasse, D. Chételat, N. Ferroni, L. Charlin, A. Lodi. Exact Combinatorial Optimization with Graph Convolutional Neural Networks. NeurIPS 2019. https://arxiv.org/abs/1906.01629
44. Z. Wang et al. Learning Cut Selection for Mixed-Integer Linear Programming via Hierarchical Sequence Model. ICLR 2023. https://arxiv.org/abs/2302.00244
45. M. Turner, T. Berthold, M. Besançon, T. Koch. Cutting Plane Selection with Analytic Centers and Multiregression. CPAIOR 2023, LNCS 13884:52–68. https://doi.org/10.1007/978-3-031-33271-5_4 ; arXiv: https://arxiv.org/abs/2212.07231
46. L. Xu, G. Mexi, K. Bestuzheva. Sparsity-driven Aggregation of Mixed Integer Programs. arXiv 2502.01192, 2025. https://arxiv.org/abs/2502.01192
47. G. Mexi et al. Scylla: a matrix-free fix-propagate-and-project heuristic for mixed-integer optimization. *Operations Research Proceedings 2023*. https://arxiv.org/abs/2307.03466
48. B. Šofranac, A. Gleixner, S. Pokutta. Accelerating domain propagation: an efficient GPU-parallel algorithm over sparse matrices. *Parallel Computing* 109:102874, 2022. https://doi.org/10.1016/j.parco.2021.102874
49. J. A. J. Hall. What's new in HiGHS (JuMP-dev 2025 slides, 17 Nov 2025). https://jump.dev/assets/jump-dev-workshops/2025/talk-julian-hall.pdf
50. HiGHS release notes v1.11–v1.15. https://github.com/ERGO-Code/HiGHS/releases
51. NVIDIA cuOpt release notes (25.10, 25.12, 26.02). https://docs.nvidia.com/cuopt/user-guide/latest/release-notes.html
52. A. Koberstein. The dual simplex method, techniques for a fast and stable implementation. PhD thesis, Universität Paderborn, 2005. (Not re-verified online in this survey; standard reference.)
53. T. Achterberg. Constraint Integer Programming. PhD thesis, TU Berlin, 2007. (Not re-verified online in this survey; standard reference.)
