r"""Stage 2: decide which flights fly in formation (and with what ground hold).

Decision model (one day, one bank of flights):

    max_x   sum_{(i,j) in E} v_ij x_ij
    s.t.    sum_{j:(i,j) in E} x_ij <= 1    for every flight i
            x_ij in {0, 1}

E contains only pairs that are geometrically profitable (SOCP saving > 0) and satisfy the
detour, ground-hold and total-delay constraints *under the predicted delays*. The pair
value v_ij depends on the planner:

* deterministic : v_ij = fuel saving assuming the predicted delays are exact
* expected      : v_ij = E[realised saving] over the predicted residual distribution
* oracle        : deterministic planner fed with the true delays (upper bound)

Execution: holds are set so that the *predicted* arrival times at J coincide. The realised
mismatch m = (eps_i - eps_hat_i) - (eps_j - eps_hat_j). If |m| <= sync_tol the pair joins
and pays absorb_cost*|m|; otherwise the formation fails and both aircraft have flown to J
for nothing and continue direct to their destination (they still pay the detour).
"""
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import LinearConstraint, milp

from .airports import XY
from .config import Params
from .geometry import solve_pair_socp, solve_pairs_mm_batch

@dataclass
class Candidate:
    i: int
    j: int
    lead_is_i: bool
    saving: float        # geometric saving if formation succeeds [kg]
    fail_loss: float     # extra fuel if formation fails [kg]
    t_join_i: float      # minutes from departure to J for flight i
    t_join_j: float
    detour_min_i: float  # extra flight time vs. direct (minutes)
    detour_min_j: float
    J: tuple | None = None  # join point (planar km), for visualisation
    S: tuple | None = None  # split point


def candidate_pairs(df, p: Params) -> list[Candidate]:
    """All geometrically profitable same-direction pairs (independent of delays).

    1. Solve the unconstrained join/split problem for every pair and both leader/follower
       orientations at once (vectorised MM).
    2. Its saving upper-bounds the constrained saving -> discard non-profitable pairs.
    3. If the unconstrained optimum violates a detour limit, re-solve that pair exactly
       with the SOCP (cvxpy / Clarabel).
    """
    O = np.array([XY[o] for o in df["origin"]])
    D = np.array([XY[d] for d in df["dest"]])
    c = df["burn"].to_numpy()
    dist = df["dist"].to_numpy()
    dirn = df["direction"].to_numpy()
    n = len(df)
    I, Jx = np.triu_indices(n, 1)
    keep = dirn[I] == dirn[Jx]
    I, Jx = I[keep], Jx[keep]
    # orientation 0: leader = i ; orientation 1: leader = j
    L = np.concatenate([I, Jx])
    F = np.concatenate([Jx, I])
    Jp, Sp, _ = solve_pairs_mm_batch(O[L], D[L], O[F], D[F], c[L], c[F], p.eta)

    def nrm(a, b):
        return np.linalg.norm(a - b, axis=1)

    shared = nrm(Jp, Sp)
    pl = nrm(O[L], Jp) + shared + nrm(Sp, D[L])
    pf = nrm(O[F], Jp) + shared + nrm(Sp, D[F])
    saving = c[L] * dist[L] + c[F] * dist[F] - (c[L] * pl + c[F] * (pf - p.eta * shared))

    best = {}
    for k in np.flatnonzero(saving > 1e-6):
        l, f = int(L[k]), int(F[k])
        Jk, Sk = Jp[k], Sp[k]
        sk, plk, pfk = saving[k], pl[k], pf[k]
        if plk > (1 + p.max_detour) * dist[l] + 1e-6 or pfk > (1 + p.max_detour) * dist[f] + 1e-6:
            g = solve_pair_socp(O[l], D[l], O[f], D[f], c[l], c[f], p.eta, p.max_detour,
                                warm=(Jk, Sk))
            if g is None or g.saving <= 1e-6:
                continue
            Jk, Sk, sk, plk, pfk = g.J, g.S, g.saving, g.path_lead, g.path_foll
        key = (min(l, f), max(l, f))
        if key not in best or sk > best[key][0]:
            best[key] = (sk, l, f, Jk, Sk, plk, pfk)

    out = []
    for (i, j), (sk, l, f, Jk, Sk, plk, pfk) in sorted(best.items()):
        path = {l: plk, f: pfk}
        fail = sum(c[k] * (np.linalg.norm(O[k] - Jk) + np.linalg.norm(Jk - D[k]) - dist[k]) for k in (i, j))
        out.append(Candidate(
            i, j, l == i, float(sk), float(fail),
            np.linalg.norm(O[i] - Jk) / p.speed_kmpm, np.linalg.norm(O[j] - Jk) / p.speed_kmpm,
            (path[i] - dist[i]) / p.speed_kmpm, (path[j] - dist[j]) / p.speed_kmpm,
            tuple(map(float, Jk)), tuple(map(float, Sk))))
    return out


def planned_hold(c: Candidate, sched, eps_hat):
    """Ground holds (h_i, h_j) that equalise predicted arrival times at J."""
    di = sched[c.i] + eps_hat[c.i] + c.t_join_i - (sched[c.j] + eps_hat[c.j] + c.t_join_j)
    return (0.0, di) if di >= 0 else (-di, 0.0)


def feasible(c: Candidate, h, p: Params) -> bool:
    return (max(h) <= p.max_hold and h[0] + c.detour_min_i <= p.max_delay
            and h[1] + c.detour_min_j <= p.max_delay)


def realised_saving(c: Candidate, mismatch, p: Params):
    m = np.abs(mismatch)
    return np.where(m <= p.sync_tol, c.saving - p.absorb_cost * m, -c.fail_loss - p.fail_penalty)


def pair_values(cands, df, eps_hat, p: Params, mode: str, model=None, rng=None):
    """Return list of (candidate, value, holds) for feasible pairs."""
    sched = df["sched"].to_numpy()
    if mode == "expected":
        R = model.sample_residuals(df, p.n_mc, rng)  # (n_flights, n_mc)
    out = []
    for c in cands:
        h = planned_hold(c, sched, eps_hat)
        if not feasible(c, h, p):
            continue
        if mode == "deterministic":
            v = c.saving
        elif mode == "expected":
            s = realised_saving(c, R[c.i] - R[c.j], p)
            v = s.mean() - p.risk_aversion * s.std()
        else:
            raise ValueError(mode)
        if v > 0:
            out.append((c, v, h))
    return out


def match_milp(n, edges):
    """Exact maximum-weight matching as a 0/1 MILP (HiGHS via scipy)."""
    if not edges:
        return []
    m = len(edges)
    A = np.zeros((n, m))
    for e, (c, _, _) in enumerate(edges):
        A[c.i, e] = A[c.j, e] = 1
    v = np.array([val for _, val, _ in edges])
    res = milp(-v, constraints=LinearConstraint(A, 0, 1), integrality=np.ones(m), bounds=(0, 1))
    return [edges[e] for e in np.flatnonzero(res.x > 0.5)]


def match_networkx(n, edges):
    G = nx.Graph()
    lookup = {}
    for c, v, h in edges:
        G.add_edge(c.i, c.j, weight=v)
        lookup[frozenset((c.i, c.j))] = (c, v, h)
    return [lookup[frozenset(e)] for e in nx.max_weight_matching(G)]


def match_greedy(n, edges):
    used, chosen = set(), []
    for c, v, h in sorted(edges, key=lambda t: -t[1]):
        if c.i not in used and c.j not in used:
            chosen.append((c, v, h))
            used |= {c.i, c.j}
    return chosen


MATCHERS = {"milp": match_milp, "networkx": match_networkx, "greedy": match_greedy}


def execute(chosen, df, eps_hat, p: Params):
    """Evaluate a plan against the realised delays."""
    eps = df["delay"].to_numpy()
    total, n_ok, delay_min = 0.0, 0, []
    for c, _, h in chosen:
        m = (eps[c.i] - eps_hat[c.i]) - (eps[c.j] - eps_hat[c.j])
        s = float(realised_saving(c, m, p))
        total += s
        n_ok += abs(m) <= p.sync_tol
        delay_min += [h[0] + c.detour_min_i, h[1] + c.detour_min_j]
    solo = float((df["burn"] * df["dist"]).sum())
    return {
        "saving_kg": total,
        "saving_pct": 100 * total / solo,
        "n_pairs": len(chosen),
        "success_rate": n_ok / len(chosen) if chosen else np.nan,
        "mean_extra_delay_paired": float(np.mean(delay_min)) if delay_min else 0.0,
        "planned_value_kg": float(sum(v for _, v, _ in chosen)),
    }


def plan_and_execute(df, cands, p: Params, eps_hat, mode, model=None, rng=None, matcher="milp"):
    edges = pair_values(cands, df, eps_hat, p, mode, model, rng)
    chosen = MATCHERS[matcher](len(df), edges)
    return execute(chosen, df, eps_hat, p), chosen
