# Formation-flight pairing under departure-delay uncertainty

**AI & Decision Making: course project P28 (prediction → optimisation)**
Team: Lenard Jannes Fehr · Yurii Ishchenko · Timothée van Beek

An aircraft flying in the wake upwash of a leader (as migratory birds do) needs less thrust. We decide:

- which transatlantic flights should fly as pairs;
- who leads;
- where the pair should join (J) and split (S);
- how long the earlier aircraft should hold on the ground.

The goal is to minimise total fuel under detour, delay and timing constraints. The two aircraft can only meet if their **departure delays** are predicted well enough, so a machine-learning delay forecast feeds the optimiser.

```
 historical flights ──► delay predictor ε̂(x) + residual model ──┐
                                                                 ▼
 today's flights ──► SOCP join/split per pair ──► pair values v_ij ──► max-weight matching (MILP) ──► plan
                                                                                                  │
                         realised delays ε ──► rendezvous succeeds iff |m| ≤ τ ──► realised fuel ◄┘
```

## Mathematical model (short version)

### 1. Join/split points (static convex optimisation)
For leader L and follower F with burn rates c_L, c_F [kg/km] and formation benefit η:

min over J, S of

  c_L(‖O_L−J‖ + ‖S−D_L‖) + c_F(‖O_F−J‖ + ‖S−D_F‖) + (c_L + (1−η)c_F)‖J−S‖

subject to ‖O_k−J‖ + ‖J−S‖ + ‖S−D_k‖ ≤ (1+δ)‖O_k−D_k‖ for k ∈ {L, F}.

- This is an SOCP, so it is convex and solved globally.
- The unconstrained optimum gives an upper bound on the saving, which we use to prune pairs.
- Closed form for symmetric parallel routes: the join angle satisfies cos θ = 1 − η/2 (θ ≈ 15° at η = 7%). This is checked numerically in `tests/`.

### 2. Timing
- Holds are chosen so that the *predicted* arrival times at J coincide.
- The realised mismatch is m = (ε_i − ε̂_i) − (ε_j − ε̂_j).
- If |m| ≤ τ, the pair joins and pays κ|m| to absorb the mismatch.
- Otherwise the formation fails: both aircraft pay their detour plus a penalty.
- Constraints: maximum hold, and maximum extra delay (hold + detour time).

### 3. Pairing (integer programming)
max Σ v_ij x_ij subject to Σ_j x_ij ≤ 1 for every flight, with x binary (maximum-weight matching). The planners differ only in how they value a pair:

| planner | v_ij |
|---|---|
| deterministic | saving assuming ε̂ is exact |
| expected value | E[realised saving] over the predicted residual distribution |
| risk-averse | E − λ·Std |
| oracle | uses the true delays (upper bound) |

### 4. Prediction (supervised learning)
- Delay regressors: constant, historical mean, linear, GBM with squared loss (conditional mean), GBM with absolute loss (median), GBM with quantile loss.
- Residual distribution: a heteroscedastic scale model with binned (Mondrian-style) calibration on held-out data.

## Main results (40 evaluation days × 80 flights, mean ± 95% CI)

| | realised fuel saving | rendezvous success |
|---|---|---|
| oracle (perfect delay knowledge) | **2.92 % ± 0.02** | 100 % |
| GBM absolute loss, expected-value planner | 1.76 % ± 0.08 | 64 % |
| GBM squared loss, deterministic | 1.71 % ± 0.07 | 62 % |
| linear, deterministic | 1.61 % ± 0.09 | 59 % |
| historical mean / schedule only | 1.25 % ± 0.08 | 47 % |

Savings are a percentage of the total solo fuel of *all* flights. Delay prediction recovers about 30% of the gap between no prediction and perfect prediction. About 1.2 percentage points stay on the table, which is the value of better delay information.

Take-aways:

1. **Accuracy and decision quality are different things (E1, E2).**
   - The decision only depends on *differences* of forecast errors between the two aircraft. A constant predictor has RMSE 27.8 min and the historical mean has 17.8 min, yet they produce **identical** plans.
   - The squared-loss GBM has the best RMSE (13.8 vs 14.3 min). The absolute-loss GBM has the better rendezvous probability (60.1 % vs 58.6 %) and a slightly higher saving. The saving difference is not statistically significant at 40 days.
2. **Uncertainty-aware planning matters exactly when failure is expensive (E3).**
   - With no failure penalty, the deterministic and expected-value planners are equivalent.
   - With a 10 t penalty per failed rendezvous, the deterministic plan *loses* 2.9 % fuel compared with not pairing at all. The expected-value planner declines risky pairs and stays at ≥ 0.
   - The expected-value planner also forecasts its own outcome well: 51 t planned vs 55 t realised per day. The deterministic planner promises 92 t.
3. **Fuel and delay trade off along a concave Pareto front (E3).** Allowing 10 → 90 min of extra delay raises the saving from 1.1 % to 2.0 %, with diminishing returns after about 30 min.
4. **Solvers (E4).**
   - Our block-Weiszfeld and vectorised majorise–minimise solvers match cvxpy to a relative error below 1e-7. MM is about 9× faster across 150 pairs.
   - Greedy matching loses about 4 % of the objective compared with the exact MILP or blossom.
5. **Decision-focused tuning (E5, extension).** Choosing the forecast quantile α by downstream saving on validation days selects α = 0.6, the same as choosing by RMSE. In this setting the decision is flat in α (1.59–1.65 %), so selection by accuracy is "good enough". We report this as a negative result.

Figures and CSVs for every number are in `results/`.

## Interactive dashboard

An interactive dashboard in the style of Lab 5: an HTML front end served by a small local Python service that runs the real pipeline from `src/ffp`. Nothing in it is precomputed or mocked.

```bash
python dashboard/server.py        # opens http://localhost:8000 in your browser
```

| Tab | What you can do |
|---|---|
| Plan a day | Choose a day, delay predictor, planner, matching algorithm and every model parameter (η, τ, failure penalty, delay/hold/detour limits, risk aversion). The day is re-planned automatically. It shows the formations on a map (join → shared segment → split, green = rendezvous met, red = missed), KPIs vs the oracle, each pair's hold, mismatch and realised saving, and every flight's predicted vs true delay. |
| Compare planners | Runs all 5 predictors × 2 planners + the oracle on the same day and parameters. |
| Experiment results | Charts and tables for E1–E5, read from `results/`. |
| Verification | Live checks: closed-form join angle, identical-route saving, own solvers vs cvxpy, exact vs greedy matching. |

Further details:
- **Exports:** the current plan as JSON and the pairs as CSV.
- **Dependencies:** none beyond `requirements.txt`. The server uses only the Python standard library, and Leaflet and Chart.js are bundled in `dashboard/vendor/`.
- **Internet:** only needed for the background map tiles.
- **Models:** the first start trains the delay models if `results/models.pkl` does not exist (about 1 min).

## Repository layout

```
src/ffp/          reusable package
  config.py         all parameters (dataclass, defaults documented inline)
  airports.py       17 real airports, planar projection, aircraft burn rates
  data.py           synthetic delay data-generating process, historical data, daily instances
  geometry.py       SOCP (cvxpy), block-Weiszfeld and vectorised MM solvers for J/S
  predict.py        delay models + calibrated residual sampling
  planner.py        candidate pairs, holds, pair values, MILP / blossom / greedy matching, execution
experiments/      exp1…exp5 scripts (each writes CSV + PNG to results/)
dashboard/        interactive HTML dashboard + local Python service (server.py)
tests/            validation against closed-form cases and known matchings (pytest)
results/          metrics, plots, tables
report/           report outline and slide plan
notebooks/, data/ placeholders (data is generated deterministically from seeds)
```

## Setup and reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh          # tests + all experiments, ~30–40 min on 2 cores
```

Each experiment can also be run alone, e.g. `cd experiments && python exp2_decisions.py`.

Reproducibility details:
- Seeds are fixed: history seed 0, evaluation days 1000–1039, validation days for E5 2000–2019. The evaluation days are disjoint from the training data.
- Set `OMP_NUM_THREADS=1` when running experiments in parallel. Otherwise scikit-learn's OpenMP threads oversubscribe the CPU and slow down badly.

## Assumptions and limitations

- **Geography and wind.** Planar (equirectangular) projection instead of great circles. No winds and no flight levels.
- **Formation benefit.** η is a single constant; it is swept from 3 to 10 % in E3. The rendezvous is binary, with a tolerance τ absorbed by speed control.
- **No recourse.** Holds are fixed before departure. Re-planning after the first departure is observed would be a natural two-stage stochastic extension.
- **Pairs only.** No three-aircraft formations. Wake-encounter safety and ATC workload are not modelled.
- **Synthetic delays.** The delay data is generated by a documented process. Replacing `data.historical_flights` with real data, such as the BTS on-time performance data or Eurocontrol data, is the obvious next step.
