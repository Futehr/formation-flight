# Model v2: mathematical formulation

Formation flight of up to $K_{\max}$ aircraft under departure-delay uncertainty.
Course project P28 (prediction → optimisation). Code: `src/ffp/formation.py`; parameters: `src/ffp/config.py`.

## 1. Sets and data

| Symbol | Meaning | Default |
|---|---|---|
| $\mathcal F$ | flights of one day, split by direction (westbound / eastbound) | 80 flights |
| $O_i, D_i$ | origin and destination of flight $i$ (latitude, longitude) | 17 real airports |
| $c_i$ | cruise fuel burn of flight $i$ [kg/km] | 5.2–7.4 |
| $s_i$ | scheduled departure [min] | |
| $\varepsilon_i$ | true departure delay [min] (unknown when planning) | |
| $\hat\varepsilon_i$ | predicted delay (stage 1) | |
| $r_i = \varepsilon_i - \hat\varepsilon_i$ | forecast error | |
| $d(\cdot,\cdot)$ | great-circle distance on the sphere | |
| $v$ | cruise speed | 15 km/min |
| $\eta$ | first follower's fuel reduction on the shared segment | 7 % |
| $\gamma$ | rear-position factor (follower $k$ gets $\eta\gamma^{k-1}$) | 1 |
| $\delta$ | max detour (relative) | 8 % |
| $H, \bar D$ | max ground hold, max induced delay | 40 min, 55 min |
| $\sigma$ | max cruise-speed change before the rendezvous | ±3 % |
| $\kappa$ | fuel penalty for off-optimal speed: fuel/km × $(1+\kappa\,\varsigma^2)$ | 10 |
| $L, \rho$ | max loiter at the rendezvous; loiter burn as a share of cruise burn | 10 min, 0.7 |
| $\pi$ | penalty per formation that does not fully form | 0 kg |
| $\omega$ | fuel-equivalent cost per minute of induced arrival delay | 0 kg/min |
| $(r_{\text{sep}}, t_{\text{sep}})$ | separation between two rendezvous | 50 km, 5 min |

A **group** $g \subseteq \mathcal F$ is a set of $2 \le |g| \le K_{\max}$ flights in the same direction.

## 2. Stage 1: delay prediction (supervised learning)

The predictor is trained on 20,000 historical flights and maps the flight features to a point forecast:
$$
\hat\varepsilon_i = f_\theta(x_i), \qquad \theta = \arg\min_\theta \sum_{n} \ell\big(\varepsilon_n - f_\theta(x_n)\big).
$$

| Model | Loss $\ell$ | Point forecast |
|---|---|---|
| Linear regression | squared | conditional mean |
| GBM, squared loss | $\ell(u) = u^2$ | conditional mean |
| GBM, absolute loss | $\ell(u) = \lvert u\rvert$ | conditional median |
| GBM, quantile loss | pinball loss $\ell_\alpha$ | conditional $\alpha$-quantile |
| Baselines | – | constant 0, constant mean |

**Error distribution.** A scale model $\hat s(x) \approx \mathbb E\lvert r \mid x\rvert$ (Poisson-loss GBM) is fitted on calibration data. The calibration flights are binned by $\hat s$. For a new flight, error scenarios $r_i^{(1)},\dots,r_i^{(N)}$ are drawn from its bin. This preserves skewness and heteroscedasticity; 80 % intervals cover 78–80 % of test flights.

## 3. Formation geometry for a group (static convex optimisation)

**Benefit per member.** Let $\eta_k$ be the fuel reduction of member $k$ on the shared segment $J \to S$.
- The aircraft with the smallest burn leads ($\eta = 0$).
- The followers are ordered by decreasing burn and receive $\eta, \eta\gamma, \eta\gamma^2, \dots$

By the **rearrangement inequality** this assignment maximises $\sum_k c_k \eta_k$, so it is the optimal ordering (verified by enumeration in `tests/test_v2.py`). With **leader rotation**, every member receives the average over all positions,
$$
\bar\eta = \tfrac{1}{|g|}\sum_{q=1}^{|g|-1} \eta\gamma^{q-1}.
$$

**Join/split problem.** Members fly $O_k \to J$ alone, $J \to S$ together and $S \to D_k$ alone:
$$
\min_{J,\,S}\;\; F_g(J,S) = \sum_{k\in g} c_k\big(d(O_k,J) + d(S,D_k)\big) + \underbrace{\Big(\sum_{k\in g} c_k(1-\eta_k)\Big)}_{w_g}\, d(J,S)
$$
$$
\text{s.t.}\quad d(O_k,J) + d(J,S) + d(S,D_k) \le (1+\delta)\, d(O_k,D_k) \qquad \forall k \in g.
$$

**Saving if all members join:**
$$
\Delta_g = \sum_{k\in g} c_k\, d(O_k,D_k) - F_g(J^\*,S^\*).
$$

**Solution method.**
1. **Convex surrogate.** Embed the airports in $\mathbb R^3$ on a sphere of radius $R$ and replace $d$ by the chord length $\lVert\cdot\rVert_2$, which is monotone in the great-circle distance. The problem becomes an SOCP: a sum of weighted norms, hence convex with a global optimum.
2. **Solver.** It is solved for all groups at once by a vectorised **majorise–minimise** iteration: $\lVert u\rVert \le \frac{\lVert u\rVert^2}{2d} + \frac d2$ at the current iterate, giving a $2\times 2$ linear system per step and a monotone objective.
3. **Projection.** $J, S$ are projected onto the sphere, and the objective and constraints are evaluated with **great-circle** distances.
4. **Repair and refinement.** Violators of the detour limit, and the selected groups, are re-optimised directly on the sphere (SLSQP, non-convex but warm-started).

**Validation.**
- For pairs, own solvers match cvxpy to $< 10^{-7}$.
- Closed form for symmetric parallel routes: $\cos\theta = 1 - \eta/2$.
- Three aircraft on one route give $\Delta = \eta\, d\,(c_2 + c_3)$.
- The surrogate loses only a small fraction of each group's saving (E4).

**Candidate groups.** All profitable feasible pairs are enumerated. A triple is generated only if all three of its pairs are candidates, and similarly for quadruples. This is a pruning heuristic. With 80 flights it gives about 1,500 pairs and about 17,000 triples.

## 4. Planned timing (departure slots)

With predicted ready times $\hat r_k = s_k + \hat\varepsilon_k$ and flight times to the join point $\tau_k = d(O_k,J)/v$:

- **Meeting time:** the last aircraft flies at nominal speed,
$$
T_g = \max_{k\in g}\big(\hat r_k + \tau_k\big).
$$
- **Ground holds and departure slots:**
$$
h_k = T_g - \hat r_k - \tau_k \;\ge 0, \qquad \text{slot}_k = T_g - \tau_k.
$$
- **Feasibility** (on the forecast):
$$
\max_k h_k \le H, \qquad \hat\Delta^{\text{arr}}_k = T_g + \frac{d(J,S)+d(S,D_k)}{v} - \Big(\hat r_k + \frac{d(O_k,D_k)}{v}\Big) \le \bar D \quad \forall k.
$$

Holding on the ground costs no fuel. That's why speed changes are kept as a recourse for errors rather than used in planning.

## 5. Execution under the true delays (recourse)

**Departure.** An aircraft cannot leave before its slot:
$$
\text{dep}_k = \max(\text{slot}_k,\; s_k + \varepsilon_k).
$$
A planned hold therefore absorbs lateness up to $h_k$ for free.

**Arrival window at $J$.** Using speed control and loitering, aircraft $k$ can be at $J$ at any time in
$$
\Big[\, \text{dep}_k + \tfrac{\tau_k}{1+\sigma},\;\; \text{dep}_k + \tfrac{\tau_k}{1-\sigma} + L \,\Big].
$$

**Who forms.** The formation consists of the largest subset $A \subseteq g$ whose windows overlap. The maximum overlap is attained at a left endpoint, so it is found by checking each member's earliest arrival time. The members meet at $t^\* = \operatorname{clip}\big(T_g, \max_A \text{lo}, \min_A \text{hi}\big)$. If $|A| < 2$, there is no formation.

**Fuel for a member $k \in A$**, with speed factor $1 + \varsigma_k$ needed to arrive at $t^\*$ and loiter time $\ell_k$:
$$
c_k\Big[d(O_k,J)(1+\kappa\varsigma_k^2) + \rho\, v\, \ell_k + (1-\eta_k^{A})\, d(J,S) + d(S,D_k)\Big].
$$
Here the benefits $\eta^{A}$ are re-assigned within $A$; the smallest burner in $A$ leads.

**Fuel for a member $k \notin A$** (it missed the rendezvous and continues directly):
$$
c_k\big[d(O_k,J) + d(J,D_k)\big].
$$

**Realised net saving of the group in scenario $r$:**
$$
S_g(r) = \sum_{k\in g} c_k\, d(O_k,D_k) - \sum_{k\in g} \text{fuel}_k(r) - \omega\sum_{k\in g} \big[\text{arr}_k(r) - \text{arr}^{\text{solo}}_k(r)\big]^+ - \pi\,\mathbb 1\{|A(r)| < |g|\}.
$$

**Model v1** is the special case:
- $K_{\max} = 2$;
- planar distances;
- departure $s_k + \varepsilon_k + h_k$;
- window $[\text{arr}_k, \text{arr}_k + \tau_{\text{sync}}]$;
- no separation.

In code, `config.LEGACY` reproduces v1 exactly (`tests/test_v2.py`).

## 6. Valuing a group (stochastic optimisation)

| Planner | Value $v_g$ |
|---|---|
| Deterministic | $S_g(0)$: assumes the forecast is exact |
| Expected value | $\mathbb E[S_g(r)] \approx \frac1N \sum_{n=1}^{N} S_g(r^{(n)})$ with $N = 300$ error scenarios from stage 1 |
| Risk-averse | $\mathbb E[S_g] - \lambda\,\mathrm{Std}[S_g]$ |
| Oracle | deterministic planner with $\hat\varepsilon = \varepsilon$ (perfect information, upper bound) |

## 7. Stage 2: selecting the formations (integer programming)

Let $x_g \in \{0,1\}$ indicate that group $g$ is flown, and let $\mathcal G$ be the candidates with $v_g > 0$. The problem is a **set packing problem with conflict constraints**:
$$
\max_{x}\;\sum_{g\in\mathcal G} v_g\, x_g
$$
$$
\text{s.t.}\quad \sum_{g \ni i} x_g \le 1 \quad \forall i \in \mathcal F \qquad\text{(each flight in at most one formation)}
$$
$$
x_g + x_h \le 1 \quad \forall (g,h) \in \mathcal C \qquad\text{(separation)}
$$
$$
x_g \in \{0,1\}.
$$

The conflict set is
$$
\mathcal C = \{(g,h) : g \cap h = \emptyset,\; d(J_g, J_h) \le r_{\text{sep}},\; \lvert T_g - T_h\rvert \le t_{\text{sep}}\}.
$$
Two rendezvous in the same airspace at the same time are not allowed. The spacing inside a formation is handled by formation-flight procedures and is not modelled.

**Solvers.**
- HiGHS (branch-and-bound), which is exact.
- A greedy heuristic, for comparison.
- Edmonds' blossom algorithm (networkx), which is exact for the special case of pairs without separation (= v1).

Set packing is NP-hard for $K_{\max} \ge 3$. In practice HiGHS solves the 80-flight instances in well under a second (E4).

## 8. Evaluation

For each of 40 evaluation days (disjoint from the training data):
1. Plan with the forecast.
2. Execute with the true delays.
3. Report the realised net saving as % of the solo fuel of all flights, the gap to the oracle, the number of formations and their sizes, the share of formations that fully formed, planned vs realised value, and the induced delay.

Experiments:

| Experiment | Content |
|---|---|
| E1 | prediction metrics vs the decision-aware rendezvous probability |
| E2 | predictor × planner comparison |
| E3 | sensitivity: failure penalty, loiter, η, delay limit (fuel–delay Pareto front), delay cost, risk aversion |
| E4 | solvers and selection algorithms |
| E5 | decision-focused choice of the forecast quantile |
| E6 | ablation from v1 to v2 and variants: $K_{\max} = 4$, leader rotation, $\gamma = 0.8$ |

## 9. Assumptions and limitations

- **Fuel model.** Constant fuel burn per km, no weight change. The formation benefit $\eta$ is a modelling assumption and should be checked against the flight-test literature.
- **Routes.** Great circles without winds or flight levels; the direct route is the solo baseline.
- **Commitment.** A member that misses the rendezvous has already flown to $J$; there is no re-optimisation after departures are observed, beyond speed control and loitering.
- **Separation.** Only between rendezvous, not along the whole trajectory; no runway or departure-slot capacity.
- **Enumeration.** Groups of size $K$ are only built from profitable sub-groups, which is a pruning heuristic.
- **Data.** Synthetic, from a documented generator; real delay data (BTS, Eurocontrol) would be the next step.
