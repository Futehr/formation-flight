# Report outline (8–12 pages) — Formation flight under delay uncertainty

> The model is now **v2**: formations of up to 3 aircraft, great-circle routes, departure slots
> with speed control and loiter, separation constraints. The full mathematics is in
> `model_formulation.md`, and v1 is kept as the baseline of the ablation (E6). Use
> `model_formulation.md` for section 2, and the README results for section 5.

Course project P28 (prediction followed by optimisation).
Team: Lenard Jannes Fehr, Yurii Ishchenko, Timothée van Beek.

## 1. Problem and motivation (≈1 page)
- A follower aircraft flying in the upwash of a leader's wingtip vortex needs less thrust. The default
  here is η = 7 % fuel reduction on the shared segment; we sweep 3–10 %. Cite flight-test and
  simulation literature for the range, and check every reference before you submit.
- The decision: which flights pair up, who leads, where they join (J) and split (S), and how long the
  earlier one holds on the ground. Constraints are detour, delay and timing.
- Why prediction matters: the two aircraft must actually meet at J. Departure delays are uncertain,
  so the plan uses *predicted* delays, and a forecast error larger than what can be absorbed en route
  breaks the rendezvous.

## 2. Mathematical formulation (≈2.5 pages)
1. **Pair subproblem (static convex optimisation).** SOCP in (J, S) with weighted Euclidean norms and
   detour constraints. Prove convexity. Use the leader/follower choice and the upper-bound pruning.
2. **Closed-form special case.** Symmetric parallel routes give the first-order condition
   cos θ = 1 − η/2 for the join angle (θ ≈ 15° at η = 7 %). Reuse the derivation and the numerical
   check from `tests/test_model.py`.
3. **Timing and the hold decision.** Choose holds h so predicted arrival times at J coincide. The
   realised mismatch is m = (ε_i − ε̂_i) − (ε_j − ε̂_j). Success if |m| ≤ τ (absorb cost κ|m|).
   Otherwise the formation fails and both aircraft pay the detour (+ penalty).
4. **Matching (integer programming).** Maximum-weight matching MILP with pair values v_ij.
   - Deterministic planner: v = saving.
   - Expected-value planner: v = E[realised saving].
   - Risk-averse planner: v = E − λ·Std. This is the link to stochastic optimisation and risk measures.
5. **Prediction stage (supervised learning).** Regression of the departure delay on features. Loss
   functions: squared loss gives the conditional mean, absolute loss the median, pinball loss a
   quantile. Residual model: a heteroscedastic scale model with binned (Mondrian) calibration.
6. **Key observation for P28.** The decision depends only on *differences* of forecast errors. Any
   constant predictor gives identical decisions, and level metrics (RMSE) are the wrong yardstick.

## 3. Method (≈1 page)
- Own solvers: block-coordinate Weiszfeld (exact alternating Fermat–Weber steps) and a vectorised
  majorise–minimise (IRLS) method. Validated against cvxpy/Clarabel.
- Matching: HiGHS MILP, networkx blossom (cross-check) and a greedy heuristic.

## 4. Implementation and data (≈1 page)
- Synthetic, documented data-generating process: non-linear mean, heteroscedastic right-skewed noise,
  and weather shared per airport per day.
- 17 real airports, planar projection, 5 aircraft types, 80 flights per day.
- Splits: train (20k) / calibration (5k) / test (5k) historical flights. The 40 evaluation days are
  separate, and the validation days for E5 are separate from the test days.
- Reproducibility: fixed seeds, `requirements.txt`, `run_all.sh`.

## 5. Experiments and results (≈3 pages)
- **E1:** accuracy metrics vs the decision-aware rendezvous probability.
- **E2:** realised saving for every predictor × planner pair, gap to the oracle, planned vs realised
  value.
- **E3:** sensitivity to failure penalty, sync tolerance and η. Fuel–delay Pareto front. Risk
  aversion λ.
- **E4:** solver accuracy and runtime. Exact vs greedy matching up to 320 flights.
- **E5 (extension):** choose the forecast quantile by downstream decision quality vs by RMSE.

## 6. Discussion (≈1 page)
- Where the model fails:
  - planar projection (no great circles, no winds);
  - the rendezvous is binary;
  - no recourse after departures are observed;
  - only pairs, no three-aircraft formations;
  - wake-encounter safety and ATC workload are not modelled.
- Possible improvements: two-stage stochastic recourse (re-plan holds after the first departure),
  wind-optimal routes, end-to-end (decision-focused) training, chance constraints.

## 7. Contributions (suggested split — adjust)
- **Member A — optimisation core:** pair SOCP, own Weiszfeld/MM solvers, closed-form validation,
  E4.
- **Member B — prediction:** data-generating process, delay models, residual calibration, E1, E5.
- **Member C — decision pipeline:** timing/holding model, matching MILP, planners, simulation, E2,
  E3.
- **Shared:** report, slides, README.

## Slide plan (12 min)
1. Birds and aircraft (motivation)
2. The decision in one picture
3. SOCP + join angle
4. Why delays matter
5. Pipeline
6. E1: RMSE vs rendezvous probability
7. E2: decision quality + oracle gap
8. E3: when uncertainty-awareness pays + Pareto front
9. E5: decision-tuned forecast
10. Limitations
11. Take-aways
