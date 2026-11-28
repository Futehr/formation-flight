r"""Model v2: formations of up to K aircraft under delay uncertainty.

Pipeline for one day (see docs/model_formulation.md for the mathematics):

1. ``candidate_groups``   enumerate same-direction groups of 2..k_max flights and solve, for
                          each group, the convex join/split problem (vectorised MM in the planar
                          projection); evaluate it with great-circle distances; enforce the
                          detour limit on the sphere (SLSQP repair for violators).
2. ``group_values``       plan departure slots so predicted arrivals at J coincide; check hold
                          and delay limits; value each group deterministically or by Monte-Carlo
                          simulation of the realised delays (expected value / risk-averse).
3. ``select_groups``      set-packing integer program: each flight in at most one group,
                          no two rendezvous closer than (sep_km, sep_min).
4. ``refine``             re-optimise J/S of the selected groups directly on the sphere.
5. ``execute``            fly the plan with the true delays: speed control (+-speed_adj) and
                          loitering at J absorb timing errors; the largest subset of a group whose
                          arrival windows overlap forms the formation; the others continue
                          directly to their destination.
"""
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.optimize import LinearConstraint, milp, minimize
from scipy.sparse import coo_matrix

from .airports import AIRPORTS, LL, XY  # live tables (filled from data/*.csv)
from .config import Params
from .geo import gc_dist, ll_to_vec, ll_to_xy, plan_dist, vec_to_ll, xy_to_ll



# ---------------------------------------------------------------------------
# formation benefit per member
# ---------------------------------------------------------------------------
def position_etas(c, p: Params, present=None):
    """Fuel reduction of every member on the shared segment.

    The smallest burner leads (benefit 0); followers are ordered by decreasing burn and
    get eta * eta_decay**(position-1). By the rearrangement inequality this assignment
    maximises sum_k c_k eta_k. With rotate_leader, every present member receives the mean
    benefit over all positions. ``c`` (..., K); ``present`` bool mask (..., K).
    """
    c = np.asarray(c, float)
    if present is None:
        present = np.ones(c.shape, bool)
    K = c.shape[-1]
    idx = np.arange(K)
    n = present.sum(-1, keepdims=True)
    lead = np.argmin(np.where(present, c, np.inf), axis=-1)[..., None]
    is_lead = idx == lead
    ci, cj = c[..., :, None], c[..., None, :]
    ahead = (cj > ci) | ((cj == ci) & (idx[None, :] < idx[:, None]))
    cnt = (ahead & (present & ~is_lead)[..., None, :]).sum(-1)
    eta = p.eta * p.eta_decay ** cnt  # position = cnt + 1
    eta = np.where(present & ~is_lead, eta, 0.0)
    if p.rotate_leader:
        cum = np.concatenate([[0.0], np.cumsum(p.eta * p.eta_decay ** np.arange(K - 1))])
        tot = cum[np.clip(n - 1, 0, K - 1)]
        eta = np.where(present, tot / np.maximum(n, 1), 0.0)
    return eta


# ---------------------------------------------------------------------------
# join/split geometry for groups of K aircraft
# ---------------------------------------------------------------------------
def solve_groups_mm(O, D, c, wJS, iters=3000, tol=1e-10, eps=1e-6):
    r"""Vectorised majorise-minimise for  min_{J,S} sum_k c_k(|O_k-J| + |S-D_k|) + w|J-S|.

    O, D: (G, K, d) points (d = 2 planar or 3 chord space); c: (G, K); wJS: (G,). Each norm is majorised by
    |u|^2/(2d) + d/2 at the current iterate, so every step solves a 2x2 linear system and
    the objective is non-increasing. Returns J, S (G, d) and the objective (G,).
    """
    J, S = O.mean(1), D.mean(1)
    last = np.full(len(O), np.inf)
    for _ in range(iters):
        dO = np.linalg.norm(J[:, None] - O, axis=2)
        dD = np.linalg.norm(S[:, None] - D, axis=2)
        dJS = np.linalg.norm(J - S, axis=1)
        f = (c * dO).sum(1) + (c * dD).sum(1) + wJS * dJS
        if np.all(last - f <= tol * f):
            break
        last = f
        aO, aD, aJ = c / np.maximum(dO, eps), c / np.maximum(dD, eps), wJS / np.maximum(dJS, eps)
        A11, A22 = aO.sum(1) + aJ, aD.sum(1) + aJ
        det = (A11 * A22 - aJ ** 2)[:, None]
        b1, b2 = (aO[..., None] * O).sum(1), (aD[..., None] * D).sum(1)
        J = (A22[:, None] * b1 + aJ[:, None] * b2) / det
        S = (aJ[:, None] * b1 + A11[:, None] * b2) / det
    return J, S, f


def _sphere_cost(x, Oll, Dll, c, wJS, smooth=1.0):
    J, S = x[:2], x[2:]
    dOJ, dSD, dJS = gc_dist(Oll, J), gc_dist(S, Dll), gc_dist(J, S)
    sm = lambda d: np.sqrt(d * d + smooth * smooth)  # noqa: E731  (removes the kink at d = 0)
    return float((c * (sm(dOJ) + sm(dSD))).sum() + wJS * sm(dJS))


def refine_on_sphere(Oll, Dll, c, wJS, J0, S0, max_detour):
    """Minimise the great-circle cost over (J, S) with SLSQP, subject to detour limits."""
    dOD = gc_dist(Oll, Dll)
    cons = []
    if np.isfinite(max_detour):
        cons = [{"type": "ineq", "fun": lambda x: (1 + max_detour) * dOD
                 - (gc_dist(Oll, x[:2]) + gc_dist(x[:2], x[2:]) + gc_dist(x[2:], Dll))}]
    x0 = np.concatenate([J0, S0])
    r = minimize(_sphere_cost, x0, args=(Oll, Dll, c, wJS), method="SLSQP", constraints=cons,
                 options={"maxiter": 200, "ftol": 1e-9})
    ok = r.success and np.all(np.isfinite(r.x)) and _sphere_cost(r.x, Oll, Dll, c, wJS) <= _sphere_cost(x0, Oll, Dll, c, wJS)
    x = r.x if ok else x0
    return x[:2], x[2:]


@dataclass
class GroupSet:
    """All candidate groups of one size K (struct of arrays)."""
    K: int
    members: np.ndarray            # (G, K) flight indices, sorted
    J: np.ndarray                  # (G, 2) lat/lon of join point
    S: np.ndarray                  # (G, 2) lat/lon of split point
    d_OJ: np.ndarray               # (G, K) km
    d_JS: np.ndarray               # (G,)
    d_SD: np.ndarray               # (G, K)
    d_JD: np.ndarray               # (G, K) used if the member misses the rendezvous
    d_OD: np.ndarray               # (G, K) direct distance
    c: np.ndarray                  # (G, K) burn [kg/km]
    eta: np.ndarray                # (G, K) benefit if all members join
    saving: np.ndarray             # (G,) kg if all join at nominal speed

    def take(self, idx):
        idx = np.asarray(idx, int)
        return GroupSet(self.K, *(getattr(self, f)[idx] for f in
                                  ("members", "J", "S", "d_OJ", "d_JS", "d_SD", "d_JD", "d_OD", "c", "eta", "saving")))

    def __len__(self):
        return len(self.members)


@dataclass
class Candidates:
    sets: dict = field(default_factory=dict)      # K -> GroupSet
    stats: dict = field(default_factory=dict)

    def __len__(self):
        return sum(len(g) for g in self.sets.values())


def _flight_arrays(df):
    Oxy = np.array([XY[o] for o in df["origin"]])
    Dxy = np.array([XY[d] for d in df["dest"]])
    Oll = np.array([LL[o] for o in df["origin"]])
    Dll = np.array([LL[d] for d in df["dest"]])
    return Oxy, Dxy, Oll, Dll, df["burn"].to_numpy(float), df["direction"].to_numpy()


def _geometry(p, Oll, Dll, Jll, Sll, Oxy=None, Dxy=None, Jxy=None, Sxy=None):
    """Distances for groups in the chosen metric. Arrays: O/D (G,K,2), J/S (G,2)."""
    if p.geometry == "sphere":
        d = lambda a, b: gc_dist(a, b)  # noqa: E731
        O, D, J, S = Oll, Dll, Jll, Sll
    else:
        d = lambda a, b: plan_dist(a, b)  # noqa: E731
        O, D, J, S = Oxy, Dxy, Jxy, Sxy
    return d(O, J[:, None]), d(J, S), d(S[:, None], D), d(J[:, None], D), d(O, D)


def _build(p, members, Oxy, Dxy, Oll, Dll, c_all, repair=True):
    """Solve and evaluate all groups given by ``members`` (G, K)."""
    K = members.shape[1]
    O, D, c = Oxy[members], Dxy[members], c_all[members]
    eta = position_etas(c, p)
    wJS = (c * (1 - eta)).sum(1)
    Ol, Dl = Oll[members], Dll[members]
    if p.geometry == "sphere":   # convex surrogate in chord space, then project onto the sphere
        J3, S3, _ = solve_groups_mm(ll_to_vec(Ol), ll_to_vec(Dl), c, wJS, tol=1e-8)
        Jll, Sll = vec_to_ll(J3), vec_to_ll(S3)
        Jxy, Sxy = ll_to_xy(Jll), ll_to_xy(Sll)
    else:
        Jxy, Sxy, _ = solve_groups_mm(O, D, c, wJS, tol=1e-8)
        Jll, Sll = xy_to_ll(Jxy), xy_to_ll(Sxy)
    dOJ, dJS, dSD, dJD, dOD = _geometry(p, Ol, Dl, Jll, Sll, O, D, Jxy, Sxy)
    cost = (c * (dOJ + dSD)).sum(1) + wJS * dJS
    saving = (c * dOD).sum(1) - cost
    path = dOJ + dJS[:, None] + dSD
    feas = np.all(path <= (1 + p.max_detour) * dOD + 1e-6, axis=1)
    n_repaired = 0
    if repair:
        # unconstrained saving upper-bounds the constrained one: repair only promising violators
        for g in np.flatnonzero(~feas & (saving > 0)):
            if p.geometry == "sphere":
                Jg, Sg = refine_on_sphere(Ol[g], Dl[g], c[g], wJS[g], Jll[g], Sll[g], p.max_detour)
                Jll[g], Sll[g] = Jg, Sg
            else:
                import cvxpy as cp
                Jv, Sv = cp.Variable(2), cp.Variable(2)
                obj = (sum(c[g, k] * (cp.norm(O[g, k] - Jv) + cp.norm(Sv - D[g, k])) for k in range(K))
                       + wJS[g] * cp.norm(Jv - Sv))
                cons = [cp.norm(O[g, k] - Jv) + cp.norm(Jv - Sv) + cp.norm(Sv - D[g, k])
                        <= (1 + p.max_detour) * dOD[g, k] for k in range(K)]
                pr = cp.Problem(cp.Minimize(obj), cons)
                pr.solve(solver=cp.CLARABEL)
                if Jv.value is None:
                    continue
                Jxy[g], Sxy[g] = Jv.value, Sv.value
                Jll[g], Sll[g] = xy_to_ll(Jxy[g]), xy_to_ll(Sxy[g])
            n_repaired += 1
        if n_repaired:
            dOJ, dJS, dSD, dJD, dOD = _geometry(p, Ol, Dl, Jll, Sll, O, D, Jxy, Sxy)
            saving = (c * dOD).sum(1) - ((c * (dOJ + dSD)).sum(1) + wJS * dJS)
            path = dOJ + dJS[:, None] + dSD
            feas = np.all(path <= (1 + p.max_detour) * dOD + 1e-6, axis=1)
    keep = feas & (saving > 1e-6)
    gs = GroupSet(K, members, Jll, Sll, dOJ, dJS, dSD, dJD, dOD, c, eta, saving).take(np.flatnonzero(keep))
    return gs, n_repaired


def candidate_groups(df, p: Params) -> Candidates:
    """All profitable, detour-feasible groups of 2..k_max same-direction flights.

    Groups of size K are only generated if all their sub-groups of size K-1 are profitable,
    and only from the ``p.max_extend`` most profitable groups of size K-1 (pruning heuristics
    that keep the enumeration tractable on large days; inactive on small ones).
    """
    Oxy, Dxy, Oll, Dll, c, dirn = _flight_arrays(df)
    n = len(df)
    I, Jx = np.triu_indices(n, 1)
    same = dirn[I] == dirn[Jx]
    out = Candidates()
    pairs, rep = _build(p, np.stack([I[same], Jx[same]], 1), Oxy, Dxy, Oll, Dll, c)
    out.sets[2] = pairs
    out.stats = {"pairs_considered": int(same.sum()), "repaired": rep}
    prev = pairs
    for K in range(3, p.k_max + 1):
        have = {tuple(m) for m in prev.members}
        if K == 3:
            adj = {i: set() for i in range(n)}
            best = prev.members[np.argsort(-prev.saving)[:p.max_extend]] if len(prev) > p.max_extend else prev.members
            have = {tuple(m) for m in best}
            for a, b in best:
                adj[a].add(b)
                adj[b].add(a)
            mem = [(a, b, k) for a, b in best for k in adj[a] & adj[b] if k > b]
        else:
            order = np.argsort(-prev.saving)[:p.max_extend]
            mem = []
            for row in prev.members[order]:
                for l in range(row[-1] + 1, n):
                    if dirn[l] != dirn[row[0]]:
                        continue
                    new = tuple(row) + (l,)
                    if all(tuple(np.delete(new, q)) in have for q in range(K - 1)):
                        mem.append(new)
        if not mem:
            break
        gs, rep = _build(p, np.array(sorted(mem)), Oxy, Dxy, Oll, Dll, c)
        out.sets[K] = gs
        out.stats[f"groups{K}_considered"] = len(mem)
        out.stats["repaired"] += rep
        prev = gs
    return out


# ---------------------------------------------------------------------------
# timing, simulation and valuation
# ---------------------------------------------------------------------------
def plan_times(gs: GroupSet, sched, eps_hat, p: Params):
    """Departure slots that make predicted arrivals at J coincide (latest member: no hold)."""
    tau = gs.d_OJ / p.speed_kmpm
    rhat = sched[gs.members] + eps_hat[gs.members]
    T = (rhat + tau).max(1)
    hold = T[:, None] - rhat - tau
    return T, hold, T[:, None] - tau


def simulate(gs: GroupSet, sched, eps, T, hold, slot, p: Params, detail=False):
    """Realised outcome of every group for delay scenarios ``eps`` (n_flights, N).

    Returns saving (G, N) [kg, net of delay cost and failure penalty] and, if detail,
    a dict with the joined mask, meeting time and per-member induced delay.
    """
    v, K = p.speed_kmpm, gs.K
    m = gs.members
    e = eps[m]                                             # (G, K, N)
    s = sched[m][..., None]
    tau = (gs.d_OJ / v)[..., None]
    if p.timing == "slot":
        dep = np.maximum(slot[..., None], s + e)           # cannot leave before the slot
        lo = dep + tau / (1 + p.speed_adj)
        tmax = tau / (1 - p.speed_adj)
        hi = dep + tmax + p.loiter_max
    else:                                                  # v1: holds added to the actual ready time
        dep = s + e + hold[..., None]
        lo = dep + tau
        hi = lo + p.sync_tol
    # largest subset with a common meeting time: maximum overlap is attained at some lo_k
    cand = lo[:, None, :, :]                               # candidate time index on axis 1
    pres = (lo[:, :, None, :] <= cand) & (cand <= hi[:, :, None, :])   # (G, k, cand, N)
    cnt = pres.sum(1)                                      # (G, cand, N)
    best = np.argmax(cnt * 1e7 - lo, axis=1)               # most members, then earliest
    A = np.take_along_axis(pres, best[:, None, None, :], axis=2)[:, :, 0, :]
    n_in = A.sum(1)
    A &= (n_in >= 2)[:, None, :]
    loA = np.where(A, lo, -np.inf).max(1)
    hiA = np.where(A, hi, np.inf).min(1)
    if p.timing == "slot":
        tstar = np.clip(T[:, None], loA, hiA)
    else:
        tstar = loA
    tstar = np.where(n_in >= 2, tstar, np.nan)[:, None, :]
    c = gs.c[..., None]
    dOJ, dSD, dJD, dOD = (x[..., None] for x in (gs.d_OJ, gs.d_SD, gs.d_JD, gs.d_OD))
    dJS = gs.d_JS[:, None, None]
    if p.timing == "slot":
        need = tstar - dep
        fly = np.clip(need, tau / (1 + p.speed_adj), tmax)
        sig = np.where(fly > 1e-9, tau / np.maximum(fly, 1e-9) - 1, 0.0)
        loiter = np.maximum(0.0, need - tmax)
        f_app = c * dOJ * (1 + p.speed_fuel_k * sig ** 2) + loiter * c * v * p.loiter_frac
    else:
        f_app = c * dOJ + p.absorb_cost * np.maximum(0.0, tstar - lo)
    cb = np.broadcast_to(gs.c[:, None, :], (len(gs), A.shape[2], K))
    eta_A = np.moveaxis(position_etas(cb, p, np.moveaxis(A, 1, 2)), 2, 1)
    f_in = f_app + c * dJS * (1 - eta_A) + c * dSD
    f_out = c * (dOJ + dJD)
    fuel = np.where(A, np.nan_to_num(f_in), f_out)
    arr = np.where(A, np.nan_to_num(tstar) + (dJS + dSD) / v, dep + tau + dJD / v)
    induced = np.maximum(0.0, arr - (s + e + dOD / v))
    saving = ((c * dOD).sum(1) - fuel.sum(1) - p.delay_cost * induced.sum(1)
              - p.fail_penalty * (n_in < K))
    if not detail:
        return saving
    return saving, {"joined": A, "n_in": n_in, "tstar": tstar[:, 0, :], "induced": induced, "dep": dep,
                    "fuel": fuel, "solo_fuel": np.broadcast_to(c * dOD, fuel.shape)}


def _value(gs, sched, eps_hat, T, hold, slot, p, mode, R, chunk=1500):
    """Planner's value of every group in ``gs`` (deterministic or expected/risk-averse)."""
    if mode == "deterministic":
        return simulate(gs, sched, eps_hat[:, None], T, hold, slot, p)[:, 0]
    val = np.empty(len(gs))
    for a in range(0, len(gs), chunk):
        b = np.arange(a, min(a + chunk, len(gs)))
        sv = simulate(gs.take(b), sched, eps_hat[:, None] + R, T[b], hold[b], slot[b], p)
        val[b] = sv.mean(1) - p.risk_aversion * sv.std(1)
    return val


def group_values(cands: Candidates, df, eps_hat, p: Params, mode, model=None, rng=None, R=None):
    """Feasible groups with positive value: list of (K, row, value, T)."""
    if mode not in ("deterministic", "expected"):
        raise ValueError(mode)
    sched = df["sched"].to_numpy(float)
    if mode == "expected" and R is None:
        R = model.sample_residuals(df, p.n_mc, rng)       # (n_flights, N)
    out = []
    for K, gs in cands.sets.items():
        if not len(gs):
            continue
        T, hold, slot = plan_times(gs, sched, eps_hat, p)
        plan_s, info = simulate(gs, sched, eps_hat[:, None], T, hold, slot, p, detail=True)
        ok = (hold.max(1) <= p.max_hold + 1e-9) & (info["induced"][..., 0].max(1) <= p.max_delay + 1e-9)
        ok &= info["n_in"][:, 0] == K
        idx = np.flatnonzero(ok)
        val = _value(gs.take(idx), sched, eps_hat, T[idx], hold[idx], slot[idx], p, mode, R)
        for r, v_, t_ in zip(idx, val, T[idx]):
            if v_ > 0:
                out.append((K, int(r), float(v_), float(t_)))
    return out


# ---------------------------------------------------------------------------
# selection: set packing with separation conflicts
# ---------------------------------------------------------------------------
def conflicts(cands: Candidates, edges, p: Params):
    """Pairs of edges whose rendezvous are closer than sep_km and sep_min (disjoint members)."""
    if p.sep_km <= 0 or p.sep_min <= 0 or not edges:
        return []
    J = np.array([cands.sets[K].J[r] for K, r, _, _ in edges])
    T = np.array([t for *_, t in edges])
    xy = ll_to_xy(J)
    cells = {}
    key = np.stack([np.floor(xy[:, 0] / p.sep_km), np.floor(xy[:, 1] / p.sep_km),
                    np.floor(T / p.sep_min)], 1).astype(int)
    for e, k in enumerate(map(tuple, key)):
        cells.setdefault(k, []).append(e)
    mem = [set(cands.sets[K].members[r]) for K, r, _, _ in edges]
    out = set()
    for (a, b, t), lst in cells.items():
        near = [e for da in (-1, 0, 1) for db in (-1, 0, 1) for dt in (-1, 0, 1)
                for e in cells.get((a + da, b + db, t + dt), [])]
        for e in lst:
            for f in near:
                if f <= e or (e, f) in out or mem[e] & mem[f]:
                    continue
                if abs(T[e] - T[f]) <= p.sep_min and gc_dist(J[e], J[f]) <= p.sep_km:
                    out.add((e, f))
    return sorted(out)


def select_milp(n_flights, cands, edges, conf, p: Params = None):
    if not edges:
        return []
    E = len(edges)
    rows, cols = [], []
    for e, (K, r, _, _) in enumerate(edges):
        for i in cands.sets[K].members[r]:
            rows.append(int(i))
            cols.append(e)
    for q, (e, f) in enumerate(conf):
        rows += [n_flights + q, n_flights + q]
        cols += [e, f]
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_flights + len(conf), E)).tocsr()
    v = np.array([val for _, _, val, _ in edges])
    p = p or Params()
    res = milp(-v, constraints=LinearConstraint(A, 0, 1), integrality=np.ones(E), bounds=(0, 1),
               options={"time_limit": p.mip_time_limit, "mip_rel_gap": p.mip_gap})
    if res.x is None:                                       # no incumbent within the limit
        return select_greedy(n_flights, cands, edges, conf)
    return [edges[e] for e in np.flatnonzero(res.x > 0.5)]


def select_greedy(n_flights, cands, edges, conf, p: Params = None):
    bad = {}
    for e, f in conf:
        bad.setdefault(e, set()).add(f)
        bad.setdefault(f, set()).add(e)
    used, chosen, picked = set(), [], set()
    for e in sorted(range(len(edges)), key=lambda e: -edges[e][2]):
        K, r, _, _ = edges[e]
        m = set(cands.sets[K].members[r].tolist())
        if used & m or bad.get(e, set()) & picked:
            continue
        chosen.append(edges[e])
        used |= m
        picked.add(e)
    return chosen


def select_networkx(n_flights, cands, edges, conf, p: Params = None):
    if conf or any(K != 2 for K, *_ in edges):
        raise ValueError("networkx matching only handles pairs without separation constraints")
    G = nx.Graph()
    lookup = {}
    for e in edges:
        a, b = cands.sets[2].members[e[1]]
        G.add_edge(int(a), int(b), weight=e[2])
        lookup[frozenset((int(a), int(b)))] = e
    return [lookup[frozenset(x)] for x in nx.max_weight_matching(G)]


SELECTORS = {"milp": select_milp, "greedy": select_greedy, "networkx": select_networkx}


# ---------------------------------------------------------------------------
# full plan for one day
# ---------------------------------------------------------------------------
def _refine_chosen(cands, chosen, df, eps_hat, p, mode, R):
    """Re-optimise J/S of the selected groups on the sphere; keep if still feasible and better."""
    if p.geometry != "sphere" or not p.refine_sphere:
        return chosen, 0.0
    sched = df["sched"].to_numpy(float)
    Oxy, Dxy, Oll, Dll, c_all, _ = _flight_arrays(df)
    gain, new = 0.0, []
    for K, r, val, T in chosen:
        gs = cands.sets[K].take([r])
        m = gs.members[0]
        wJS = (gs.c[0] * (1 - gs.eta[0])).sum()
        J, S = refine_on_sphere(Oll[m], Dll[m], gs.c[0], wJS, gs.J[0], gs.S[0], p.max_detour)
        dOJ, dJS, dSD, dJD, dOD = _geometry(p, Oll[m][None], Dll[m][None], J[None], S[None])
        sav = float((gs.c[0] * dOD[0]).sum() - ((gs.c[0] * (dOJ[0] + dSD[0])).sum() + wJS * dJS[0]))
        path = dOJ[0] + dJS[0] + dSD[0]
        if sav > gs.saving[0] + 1e-6 and np.all(path <= (1 + p.max_detour) * dOD[0] + 1e-6):
            ng = GroupSet(K, gs.members, J[None], S[None], dOJ, dJS, dSD, dJD, dOD, gs.c, gs.eta, np.array([sav]))
            T2, h2, s2 = plan_times(ng, sched, eps_hat, p)
            ps, info = simulate(ng, sched, eps_hat[:, None], T2, h2, s2, p, detail=True)
            if h2.max() <= p.max_hold + 1e-9 and info["induced"][..., 0].max() <= p.max_delay + 1e-9:
                v2 = float(_value(ng, sched, eps_hat, T2, h2, s2, p, mode, R)[0])
                if v2 >= val:
                    gain += sav - gs.saving[0]
                    new.append(("R", ng, v2, float(T2[0])))
                    continue
        new.append(("C", gs, val, T))
    return new, gain


def plan_day(df, cands: Candidates, p: Params, eps_hat, mode, model=None, rng=None, selector="milp"):
    """Plan and execute one day. Returns (summary dict, list of executed group records)."""
    R = model.sample_residuals(df, p.n_mc, rng) if mode == "expected" else None
    edges = group_values(cands, df, eps_hat, p, mode, model, rng, R)
    conf = conflicts(cands, edges, p)
    chosen = SELECTORS[selector](len(df), cands, edges, conf, p)
    if p.geometry == "sphere" and p.refine_sphere:
        groups, refine_gain = _refine_chosen(cands, chosen, df, eps_hat, p, mode, R)
    else:
        groups, refine_gain = [("C", cands.sets[K].take([r]), v, T) for K, r, v, T in chosen], 0.0
    planned_value = sum(v for _, _, v, _ in groups)
    return execute(groups, df, eps_hat, p, planned_value, refine_gain, len(edges), len(conf))


def execute(groups, df, eps_hat, p: Params, planned_value=0.0, refine_gain=0.0, n_edges=0, n_conf=0):
    sched = df["sched"].to_numpy(float)
    eps = df["delay"].to_numpy(float)
    total, records, full, delays, sizes = 0.0, [], 0, [], []
    for _, gs, val, _ in groups:
        T, hold, slot = plan_times(gs, sched, eps_hat, p)
        s, info = simulate(gs, sched, eps[:, None], T, hold, slot, p, detail=True)
        joined = info["joined"][0, :, 0]
        total += float(s[0, 0])
        full += int(joined.all())
        delays += info["induced"][0, :, 0].tolist()
        sizes.append(gs.K)
        records.append({"gs": gs, "value": val, "T": float(T[0]), "hold": hold[0], "slot": slot[0],
                        "joined": joined, "tstar": float(info["tstar"][0, 0]),
                        "induced": info["induced"][0, :, 0], "dep": info["dep"][0, :, 0],
                        "fuel": info["fuel"][0, :, 0], "solo_fuel": info["solo_fuel"][0, :, 0],
                        "realised": float(s[0, 0])})
    if p.geometry == "sphere":
        solo = float((df["burn"] * gc_dist(np.array([LL[o] for o in df["origin"]]),
                                           np.array([LL[d] for d in df["dest"]]))).sum())
    else:
        solo = float((df["burn"] * df["dist"]).sum())
    n = len(groups)
    return {
        "saving_kg": total, "saving_pct": 100 * total / solo, "solo_fuel_kg": solo,
        "n_groups": n, "n_pairs": n, "n_in_formation": int(sum(sizes)),
        "mean_group_size": float(np.mean(sizes)) if sizes else 0.0,
        "groups_by_size": {k: sizes.count(k) for k in sorted(set(sizes))},
        "success_rate": full / n if n else np.nan,
        "mean_extra_delay_paired": float(np.mean(delays)) if delays else 0.0,
        "planned_value_kg": planned_value, "refine_gain_kg": refine_gain,
        "candidate_edges": n_edges, "separation_conflicts": n_conf,
    }, records


def plan_and_execute(df, cands, p, eps_hat, mode, model=None, rng=None, matcher="milp"):
    """Same signature as the v1 planner (used by the experiment scripts)."""
    return plan_day(df, cands, p, eps_hat, mode, model, rng, matcher)
