# Formation-flight pairing under departure-delay uncertainty

**AI & Decision Making: course project P28 (prediction → optimisation)**
Team: Lenard Jannes Fehr · Yurii Ishchenko · Timothée van Beek

An aircraft flying in the wake upwash of a leader (as migratory birds do) needs less thrust. We decide:

- which transatlantic flights fly together, in **formations of up to 3 (optionally 4) aircraft**;
- who leads and in which order the others follow;
- where the formation joins (J) and splits (S), on **great-circle routes**;
- when each aircraft departs (ground-hold slots).

The goal is to minimise total fuel under detour, delay, timing and separation constraints. The aircraft can only meet if their **departure delays** are predicted well enough, so a machine-learning delay forecast and its error distribution feed the optimiser.

```
 historical flights ──► delay predictor ε̂(x) + error distribution ───────────────┐
                                                                                  ▼
 today's flights ──► groups of 2–3 ──► convex join/split (chord-space SOCP,      group values v_g
                     (same direction)   refined on the sphere)                   (deterministic /
                                                                                  expected / risk-averse)
                                                                                  ▼
                                set packing MILP with separation conflicts ──► formations + departure slots
                                                                                  │
 realised delays ε ──► speed control ±3 % + loiter ≤ 10 min ──► who actually meets ──► realised net fuel
```

The full mathematical formulation is in **[`report/model_formulation.md`](report/model_formulation.md)**.

## Model v2 in short

| Component | Formulation | Course topic |
|---|---|---|
| Delay prediction | GBM / linear / quantile regression + calibrated, heteroscedastic error distribution | supervised learning |
| Who leads | smallest burner leads; followers ordered by decreasing burn (optimal by the rearrangement inequality); optional leader rotation and decreasing rear-position benefit | – |
| Join/split points | convex SOCP: $\min_{J,S}\sum_k c_k(d(O_k,J)+d(S,D_k)) + \sum_k c_k(1-\eta_k)\,d(J,S)$ s.t. detour ≤ 8 %; solved in chord space by a vectorised majorise–minimise method, then refined on the sphere | static convex optimisation |
| Timing | departure slots that make predicted arrivals at J coincide; holds ≤ 40 min, induced delay ≤ 55 min | – |
| Recourse | speed ±3 % (fuel penalty $1+\kappa\varsigma^2$) and loiter ≤ 10 min; the largest subset whose arrival windows overlap forms the formation | stochastic optimisation (recourse) |
| Group value | deterministic, expected value (Monte-Carlo over 300 error scenarios), or mean − λ·std | decision under uncertainty, risk |
| Selection | set packing MILP: each flight in ≤ 1 formation, no two rendezvous within 50 km and 5 min | integer programming |
| Multi-objective | fuel vs. delay: delay limit sweep (Pareto front) and a delay cost in kg/min | multi-objective optimisation |

The first model (v1: pairs, planar distances, a fixed 10-min tolerance, no separation) is kept as `config.LEGACY`. It is reproduced exactly by the new code, and its results are archived in `results/v1/`.

## Main results (model v2, 40 evaluation days × 80 flights, mean ± 95 % CI)

| Planner | Realised net fuel saving | Formations fully met | Extra delay per aircraft in formation |
|---|---|---|---|
| Oracle (perfect delay knowledge) | **3.51 % ± 0.03** | 100 % | 14 min |
| GBM squared loss, expected-value planner | 3.11 % ± 0.06 | 86 % | 18 min |
| GBM squared loss, deterministic | 3.09 % ± 0.06 | 85 % | 17 min |
| Linear, deterministic | 3.04 % ± 0.07 | 84 % | 18 min |
| GBM absolute loss (median), deterministic | 2.96 % ± 0.07 | 81 % | 15 min |
| Historical mean | 2.93 % ± 0.09 | 78 % | 18 min |
| Schedule only (predict 0 delay) | 1.63 % ± 0.08 | 31 % | 7 min |

Savings are net of detours, speed changes and loitering, as a percentage of the solo fuel of *all* 80 flights. On a typical day about 29 formations carry 78 of the 80 aircraft; two thirds of the formations have 3 aircraft.

Take-aways:

1. **Ablation, v1 → v2 (E6).** On 20 days, expected-value planner:

   | Step | Saving | Change | Why |
   |---|---|---|---|
   | v1 | 1.77 % | | |
   | + great-circle geometry | 1.79 % | | |
   | + departure slots, speed control, loiter | 2.38 % | +0.6 pp | meetups succeed 84 % instead of 63 %; a planned hold now absorbs lateness for free |
   | + formations of 3 | 2.93 % | +0.55 pp | |
   | + separation (= v2) | 2.93 % | ≈ 0 | despite about 660 conflicting candidate pairs per day, the MILP finds equally good alternatives |

   Variants of v2:
   - up to 4 aircraft: +0.17 pp, at higher computation time;
   - leader rotation for fairness: −0.16 pp;
   - lower benefit for rear positions (γ = 0.8): −0.22 pp.
2. **Accuracy is not decision quality (E1, E2, E5).**
   - In v2 an aircraft cannot leave before its slot, so *under*-predicting a delay is much worse than over-predicting. The median forecast (absolute loss) has the best MAE but under-predicts skewed delays: it saves 0.13 pp less than the mean forecast.
   - In v1, where only differences of errors mattered, the constant predictors gave identical plans.
3. **Decision-focused tuning (E5).** We trained quantile forecasts for α = 0.3…0.9 and chose α on validation days.
   - **Fuel only:** RMSE picks α = 0.6, but the decision picks **α = 0.9**. On 40 test days this saves **+0.31 ± 0.04 pp** more fuel (paired), although its RMSE is 43 % worse.
   - **The catch:** later slots mean about 29 instead of 17 min of extra delay per aircraft.
   - **With a delay cost of 25 kg-equivalent per minute:** the decision also picks α = 0.6. The best forecast depends on the objective, not on its accuracy.
4. **Uncertainty-aware planning (E2, E3).** Without a failure penalty, the expected-value planner is only slightly better than the deterministic one (+0.02 pp, not significant). But it predicts its own outcome well: 95 t planned vs 99 t realised per day, whereas the deterministic planner promises 112 t and gets 98 t. E3 shows when it pays off (see below).
5. **Solvers (E4).**
   - Own MM / Weiszfeld solvers match cvxpy to below 1e-7, and MM is about 5–9× faster (it solves all pairs at once).
   - The convex chord-space surrogate loses on average 9 % of a triple's saving relative to the true sphere optimum; the selected formations are therefore refined on the sphere, which recovers about 3.5 t per day.
   - Exact set packing beats greedy by 4–5 %. It takes 0.3 s for 80 flights and about 12 s for 120 flights (5,600 candidate groups, 4,300 conflicts).

6. **Sensitivity (E3, 20 days).**

   | What is varied | Finding |
   |---|---|
   | Failure penalty (per formation not fully formed) | The value of uncertainty-awareness grows with the penalty: at 10 t the expected-value planner saves **1.96 %** vs 1.57 % for the deterministic one (GBM squared), and 1.50 % vs 1.01 % (GBM absolute). It flies fewer, safer formations. |
   | Loiter at the rendezvous | 0 min → 2.66 %, 10 min → 3.08 %, 20 min → 3.15 %, then no further gain. |
   | Formation benefit η | Roughly linear: η = 3 % → 1.1 %, η = 10 % → 4.6 %. |
   | Max extra delay | The **fuel–delay Pareto front** is concave: 10 min → 1.76 % saving (8 min mean extra delay), 30 min → 2.80 % (15 min), 90 min → 3.60 % (34 min). |
   | Delay cost | 20 kg-equivalent per minute already reduces the net saving to 2.3 %; above about 100 kg/min (a realistic airline cost of delay) formations are rarely worth it. At high delay cost the median forecast beats the mean forecast, because it plans earlier slots. |
   | Risk aversion λ (at a 5 t penalty) | Penalising the spread lowers the mean saving (2.46 % → 1.51 % at λ = 1). Risk aversion buys predictability, not fuel. |

Figures and CSVs for every number are in `results/`; v1 results are in `results/v1/`.

## Interactive dashboard

```bash
python dashboard/server.py        # opens http://localhost:8000 in your browser
```

The dashboard keeps the visual design of the team's original P28 dashboard: dark map, animated aircraft, V-formations, rendezvous pulses, playback controls and the sidebar with flight cards. **Everything it shows is computed live by model v2** through a small local Python service; nothing is precomputed.

| Part | What it does |
|---|---|
| Original Routes / Optimized Formations | All flights flying direct (with their true delays) vs the optimised plan flown with the true delays. |
| Scenario & Planner | Choose the day, direction (eastbound / westbound), delay predictor and planner (expected value / deterministic / oracle). |
| Constraints & Parameters | Max formation size, delay, ground hold, detour, drag reduction, speed adjustment, loiter. Advanced: rear-position factor, separation, failure penalty, delay cost, risk aversion, distances, timing model, selection algorithm, leader rotation. The day re-plans automatically. |
| Map | Great-circle routes. Formations fly from the join point (RV) to the split point (SEP) in V-formation. Aircraft that miss the rendezvous are shown in red. The HUD shows aircraft in the air, aircraft in formation and the wake savings so far. |
| Analytics Summary | Net fuel saved (this direction and whole day), gap to the oracle, planned vs realised savings, every formation's members, status and savings. |
| Flight cards | Predicted vs true delay, aircraft, role in the formation, ground hold, extra delay, realised fuel burn, joined or missed. |
| Compare / Results / Verification | All predictors × planners on the same day; saved experiment results (E2, E5, E6); live numerical checks. |
| Export | The plan as JSON and the formations as CSV. |

Further details:
- **Classic view:** the previous table-based analysis view, with every E1–E6 table, is still available at `http://localhost:8000/classic.html`.
- **Dependencies:** none beyond `requirements.txt`. Tailwind CSS is precompiled in `dashboard/vendor/tailwind.css`. To rebuild it after changing classes, run `npx tailwindcss@3 -c dashboard/vendor/tailwind.config.js -i dashboard/vendor/tailwind.in.css -o dashboard/vendor/tailwind.css --minify`.
- **Map data:** the map outline (`dashboard/vendor/worldmap.js`) comes from the original dashboard. Internet is only needed for the Inter web font; the system font is used otherwise.

## Repository layout

```
src/ffp/          reusable package
  config.py         all parameters (dataclass, defaults documented inline)
  airports.py       17 real airports, planar projection, aircraft burn rates
  data.py           synthetic delay data-generating process, historical data, daily instances
  geo.py            great-circle, chord-space and planar geometry helpers
  formation.py      MODEL v2: groups, join/split, slots, recourse simulation, valuation, set packing
  geometry.py       pair solvers of v1: SOCP (cvxpy), block-Weiszfeld, vectorised MM
  predict.py        delay models + calibrated residual sampling
  planner.py        model v1 (pairs), kept for reference and the ablation
experiments/      exp1…exp6 scripts (each writes CSV + PNG to results/)
dashboard/        interactive dashboard (index.html, original team design) + classic view + local Python service (server.py)
tests/            validation against closed-form cases, enumeration and v1 (pytest, 21 tests)
results/          metrics, plots, tables (results/v1/ = first model)
report/           model_formulation.md (full maths), report outline and slide plan
notebooks/, data/ placeholders (data is generated deterministically from seeds)
```

## Setup and reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh          # tests + all experiments, ~2 h on 2 cores
```

Each experiment can also be run alone, e.g. `cd experiments && python exp2_decisions.py`.

Reproducibility details:
- Seeds are fixed: history seed 0, evaluation days 1000–1039 (E3 and E6 use 1000–1019), validation days for E5 2000–2019. The evaluation days are disjoint from the training data.
- Set `OMP_NUM_THREADS=1` when running experiments in parallel. Otherwise scikit-learn's OpenMP threads oversubscribe the CPU and slow down badly.

## Assumptions and limitations

- **Fuel model.** Constant fuel burn per km, with no weight change, winds or flight levels. The formation benefit η (7 %) is an assumption that should be checked against the flight-test literature; it is swept from 3 to 10 % in E3.
- **Commitment.** An aircraft that misses the rendezvous has already flown to J. Plans are fixed at departure; the only recourse is speed control and loitering.
- **Separation.** Only between rendezvous, not along the whole trajectory or at runways. Spacing inside a formation is left to formation-flight procedures.
- **Group enumeration.** Groups of size K are only built from profitable sub-groups (pruning heuristic). Groups of 4 are built from the best 3,000 triples.
- **Synthetic delays.** The delay data comes from a documented generator. Real data (BTS on-time performance, Eurocontrol) is the obvious next step.
