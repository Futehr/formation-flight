"""Local service for the formation-flight dashboard (Lab-5 style architecture).

    python dashboard/server.py            -> http://localhost:8000

The HTML page (dashboard/index.html) calls this service; every number shown in the
dashboard is computed here by the project's own pipeline (src/ffp) - nothing is mocked.

Endpoints (all GET, JSON):
    /api/meta                 models, planners, matchers and default parameters
    /api/plan?...             plan one day and fly it with the true delays
    /api/compare?...          run every predictor x planner (+ oracle) on the same day
    /api/results              saved experiment tables from results/ (E1-E6)
    /api/verify               live numerical checks (closed-form join angle, solver agreement)
"""
import json
import math
import os
import sys
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import candidates, dates, flights, trained_models  # noqa: E402
from ffp.airports import AIRCRAFT, AIRPORTS, CONGESTION, REGION, XY  # noqa: E402
from ffp.config import DEFAULT, LEGACY, with_  # noqa: E402
from ffp.synth import sample_instance  # noqa: E402  (only for the v1 reproduction check)
from ffp.formation import LL, SELECTORS, candidate_groups, plan_day, position_etas  # noqa: E402
from ffp.geo import gc_dist  # noqa: E402
from ffp.geometry import solve_pair_socp, solve_pair_weiszfeld, solve_pairs_mm_batch  # noqa: E402
from ffp.planner import MATCHERS as V1_MATCHERS  # noqa: E402

PORT = int(os.environ.get("PORT", 8000))
LOCK = threading.Lock()  # sklearn/cvxpy calls are serialised
print("Loading the delay models (trained automatically on the first start, a few seconds)...", flush=True)
MODELS = {m.name: m for m in trained_models()}
ORACLE_CACHE: dict = {}
CAND_CACHE: dict = {}


def _bool(x):
    if str(x).lower() in ("1", "true", "yes", "on"):
        return True
    if str(x).lower() in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"not a boolean: {x}")


PARAM_SPEC = {  # name: (type, min, max) or (type, allowed values)
    "eta": (float, 0.0, 0.3), "eta_decay": (float, 0.0, 1.0), "rotate_leader": (_bool, None),
    "k_max": (int, 2, 4), "geometry": (str, ("sphere", "planar")), "refine_sphere": (_bool, None),
    "timing": (str, ("slot", "tolerance")),
    "max_detour": (float, 0.0, 0.5), "max_hold": (float, 0, 240), "max_delay": (float, 0, 240),
    "sep_km": (float, 0, 500), "sep_min": (float, 0, 60),
    "speed_adj": (float, 0.0, 0.1), "loiter_max": (float, 0, 60),
    "sync_tol": (float, 0.5, 60), "fail_penalty": (float, 0, 50000), "delay_cost": (float, 0, 1000),
    "risk_aversion": (float, 0, 5),
}
def _params(q):
    kw = {}
    for k, spec in PARAM_SPEC.items():
        if k not in q:
            continue
        typ = spec[0]
        v = typ(q[k][0])
        if typ in (int, float) and not (spec[1] <= v <= spec[2]):
            raise ValueError(f"{k}={v} outside [{spec[1]}, {spec[2]}]")
        if typ is str and v not in spec[1]:
            raise ValueError(f"{k} must be one of {spec[1]}")
        kw[k] = v
    return with_(DEFAULT, **kw)


def _date(q):
    ds = sorted(flights()["date"].unique())
    d = q.get("date", [dates()[2][0]])[0]
    if d not in ds:
        raise ValueError(f"unknown date {d}; available: {ds}")
    return d


def _seed(date):
    return int(pd.Timestamp(date).strftime("%Y%m%d"))


def _r(x, d=4):
    return [round(float(v), d) for v in x]


def _run(df, cands, p, model_name, mode, selector, seed):
    """Plan one day with one predictor/planner and fly it with the true delays."""
    if mode == "oracle":
        eps_hat, plan_mode, model = df["delay"].to_numpy(), "deterministic", None
    else:
        model = MODELS[model_name]
        eps_hat, plan_mode = model.predict(df), mode
    summary, records = plan_day(df, cands, p, eps_hat, plan_mode, model, np.random.default_rng(seed), selector)
    return eps_hat, summary, records


def plan(q):
    p = _params(q)
    date = _date(q)
    seed = _seed(date)
    model_name = q.get("model", ["GBM (absolute loss)"])[0]
    mode = q.get("mode", ["expected"])[0]
    selector = q.get("matcher", ["milp"])[0]
    if mode not in ("deterministic", "expected", "oracle"):
        raise ValueError("mode must be deterministic, expected or oracle")
    if model_name not in MODELS and mode != "oracle":
        raise ValueError(f"unknown model {model_name}")
    if selector not in SELECTORS:
        raise ValueError(f"unknown selection method {selector}")
    t0 = time.perf_counter()
    df, cands = candidates(p, date)
    eps_hat, summary, records = _run(df, cands, p, model_name, mode, selector, seed)
    okey = (date,) + tuple(sorted(p.__dict__.items()))
    if okey not in ORACLE_CACHE:                 # the oracle does not depend on predictor or planner
        if len(ORACLE_CACHE) > 50:
            ORACLE_CACHE.clear()
        ORACLE_CACHE[okey] = _run(df, cands, p, model_name, "oracle", "milp", seed)[1]
    oracle = ORACLE_CACHE[okey]
    eps = df["delay"].to_numpy()
    in_group = {}
    groups = []
    for g, rec in enumerate(records):
        gs = rec["gs"]
        mem = [int(x) for x in gs.members[0]]
        eta = position_etas(gs.c, p)[0]
        order = sorted(range(gs.K), key=lambda k: (eta[k] > 0, -gs.c[0, k]))   # leader first, then by position
        for k, i in enumerate(mem):
            in_group[i] = g
        n_in = int(rec["joined"].sum())
        groups.append({
            "members": mem, "order": [mem[k] for k in order], "K": gs.K,
            "J": _r(gs.J[0]), "S": _r(gs.S[0]), "shared_km": round(float(gs.d_JS[0])),
            "value_kg": round(rec["value"], 1), "saving_if_all_join_kg": round(float(gs.saving[0]), 1),
            "realised_kg": round(rec["realised"], 1), "n_joined": n_in,
            "status": "full" if n_in == gs.K else ("partial" if n_in >= 2 else "failed"),
            "meet_T_plan": round(rec["T"], 1), "meet_T_real": None if math.isnan(rec["tstar"]) else round(rec["tstar"], 1),
            "members_detail": [{
                "flight": mem[k], "eta": round(float(eta[k]), 4), "hold": round(float(rec["hold"][k]), 1),
                "slot": round(float(rec["slot"][k]), 1), "dep": round(float(rec["dep"][k]), 1),
                "joined": bool(rec["joined"][k]), "induced_delay": round(float(rec["induced"][k]), 1),
                "to_join_km": round(float(gs.d_OJ[0, k])), "error": round(float(eps[mem[k]] - eps_hat[mem[k]]), 1),
                "fuel_kg": round(float(rec["fuel"][k]), 1), "solo_fuel_kg": round(float(rec["solo_fuel"][k]), 1),
            } for k in range(gs.K)],
        })
    flights = []
    for k, r in enumerate(df.itertuples()):
        flights.append({
            "id": k, "flight_id": str(r.flight_id), "origin": r.origin, "dest": r.dest, "direction": r.direction,
            "aircraft": r.aircraft, "airline": r.airline, "burn": r.burn, "sched_min": round(r.sched, 1),
            "weather": round(float(getattr(r, "weather", float("nan"))), 2), "pred_delay": round(float(eps_hat[k]), 1),
            "true_delay": round(float(eps[k]), 1), "group": in_group.get(k),
            "o": AIRPORTS[r.origin], "d": AIRPORTS[r.dest],
            "dist_km": round(float(gc_dist(LL[r.origin], LL[r.dest]))),
        })
    return {
        "params": {**p.__dict__, "date": date, "seed": seed, "model": model_name, "mode": mode, "matcher": selector},
        "summary": {**summary, "candidates": len(cands),
                    "candidates_by_size": {k: len(v) for k, v in cands.sets.items()}},
        "oracle": oracle, "groups": groups, "flights": flights,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def compare(q):
    p = _params(q)
    date = _date(q)
    seed = _seed(date)
    df, cands = candidates(p, date)
    rows = []
    for name in MODELS:
        for mode in ("deterministic", "expected"):
            rows.append({"model": name, "mode": mode, **_run(df, cands, p, name, mode, "milp", seed)[1]})
    rows.append({"model": "oracle (true delays)", "mode": "oracle", **_run(df, cands, p, None, "oracle", "milp", seed)[1]})
    return {"date": date, "rows": rows}


def _csv(name):
    f = ROOT / "results" / name
    if not f.exists():
        return None
    return json.loads(pd.read_csv(f).to_json(orient="records"))


def results():
    return {n: _csv(f) for n, f in {
        "e1": "e1_prediction_metrics.csv", "e2": "e2_decision_summary.csv", "e3": "e3_sensitivity.csv",
        "e4_sub": "e4_subproblem_solvers.csv", "e4_match": "e4_matching_summary.csv",
        "e4_sphere": "e4_sphere_refinement.csv", "e5": "e5_alpha_sweep.csv", "e5_test": "e5_test.csv",
        "e6": "e6_ablation.csv"}.items()}


def verify():
    out = []
    eta, c, h, L = DEFAULT.eta, 6.0, 200.0, 5000.0
    g = solve_pair_socp(np.array([0, -h / 2]), np.array([L, -h / 2]), np.array([0, h / 2]),
                        np.array([L, h / 2]), c, c, eta, np.inf)
    theta = math.degrees(math.atan2(h / 2, g.J[0]))
    out.append({"check": "Join angle, symmetric parallel routes",
                "expected": f"arccos(1 - eta/2) = {math.degrees(math.acos(1 - eta / 2)):.4f} deg",
                "computed": f"{theta:.4f} deg (cvxpy SOCP)",
                "pass": bool(abs(theta - math.degrees(math.acos(1 - eta / 2))) < 1e-2)})
    O, D = np.array([0.0, 0.0]), np.array([5000.0, 0.0])
    g = solve_pair_socp(O, D, O, D, 5.2, 7.4, eta, np.inf)
    out.append({"check": "Identical routes: saving = eta * c_F * d", "expected": f"{eta * 7.4 * 5000:.2f} kg",
                "computed": f"{g.saving:.2f} kg", "pass": bool(abs(g.saving - eta * 7.4 * 5000) < 1e-3 * eta * 7.4 * 5000)})
    a, b, cc, d = (XY[k] for k in ("LHR", "JFK", "CDG", "BOS"))
    s = solve_pair_socp(a, b, cc, d, AIRCRAFT["A350"], AIRCRAFT["A330"], eta, np.inf).cost
    w = solve_pair_weiszfeld(a, b, cc, d, AIRCRAFT["A350"], AIRCRAFT["A330"], eta).cost
    m = solve_pairs_mm_batch(a[None], b[None], cc[None], d[None], np.array([AIRCRAFT["A350"]]),
                             np.array([AIRCRAFT["A330"]]), eta)[2][0]
    out.append({"check": "LHR-JFK + CDG-BOS: own solvers vs cvxpy", "expected": f"{s:.3f} kg (cvxpy)",
                "computed": f"Weiszfeld {w:.3f} kg, MM {m:.3f} kg",
                "pass": bool(abs(w - s) / s < 1e-6 and abs(m - s) / s < 1e-6)})
    from ffp.planner import Candidate
    cand = lambda i, j: Candidate(i, j, True, 100, 10, 0, 0, 0, 0)  # noqa: E731
    edges = [(cand(0, 1), 3.0, (0, 0)), (cand(1, 2), 4.0, (0, 0)), (cand(2, 3), 3.0, (0, 0))]
    vals = {k: sum(v for _, v, _ in f(4, edges)) for k, f in V1_MATCHERS.items()}
    out.append({"check": "Matching on path a-b-c-d (3, 4, 3)", "expected": "exact = 6, greedy = 4",
                "computed": ", ".join(f"{k} = {v:g}" for k, v in vals.items()),
                "pass": bool(vals["milp"] == 6 and vals["networkx"] == 6 and vals["greedy"] == 4)})
    # v2: three aircraft on an identical route (sphere): saving = eta * (c2 + c3) * d
    from ffp.formation import _build
    from ffp.geo import ll_to_vec
    O3, D3 = np.tile(LL["LHR"], (3, 1)), np.tile(LL["JFK"], (3, 1))
    c3 = np.array([5.2, 6.0, 7.4])
    gs3, _ = _build(DEFAULT, np.array([[0, 1, 2]]), ll_to_vec(O3), ll_to_vec(D3), O3, D3, c3)
    d = float(gc_dist(LL["LHR"], LL["JFK"]))
    exp3 = eta * (6.0 + 7.4) * d
    out.append({"check": "v2: 3 aircraft on LHR-JFK, great circle", "expected": f"eta*(c2+c3)*d = {exp3:.1f} kg",
                "computed": f"{gs3.saving[0]:.1f} kg (smallest burner leads)",
                "pass": bool(abs(gs3.saving[0] - exp3) < 1e-3 * exp3)})
    # v2 with v1 settings reproduces the v1 planner
    from ffp import planner as P1
    p = with_(LEGACY, n_flights=30)
    df = sample_instance(p, 7)
    eh = df["delay"].to_numpy() * 0.8
    r1, _ = P1.plan_and_execute(df, P1.candidate_pairs(df, p), p, eh, "deterministic")
    r2, _ = plan_day(df, candidate_groups(df, p), p, eh, "deterministic")
    out.append({"check": "v2 with v1 settings reproduces v1", "expected": f"{r1['saving_kg']:.1f} kg, {r1['n_pairs']} pairs",
                "computed": f"{r2['saving_kg']:.1f} kg, {r2['n_groups']} groups",
                "pass": bool(abs(r1["saving_kg"] - r2["saving_kg"]) <= 1e-3 * abs(r1["saving_kg"]) and r1["n_pairs"] == r2["n_groups"])})
    return {"checks": out}


def meta():
    df = flights()
    tr, cal, ev = dates()
    corr = df[df.date.isin(ev)]["direction"].value_counts()
    return {"models": list(MODELS), "modes": ["deterministic", "expected", "oracle"], "matchers": list(SELECTORS),
            "defaults": DEFAULT.__dict__, "param_spec": {k: list(v[1:]) if v[1] is not None else None for k, v in PARAM_SPEC.items()},
            "airports": {k: {"latlon": v, "region": REGION[k], "congestion": CONGESTION[k]} for k, v in AIRPORTS.items()},
            "aircraft": AIRCRAFT,
            "dates": sorted(df["date"].unique()), "train_dates": tr, "calibration_dates": cal, "eval_dates": ev,
            "corridors": [{"code": c, "label": c.replace(">", " → "), "flights_on_eval_days": int(n)} for c, n in corr.items()],
            "n_flights": int(len(df))}


def _clean(o):
    """Make results strict-JSON safe: NaN/inf -> null, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


ROUTES = {"/api/meta": lambda q: meta(), "/api/plan": plan, "/api/compare": compare,
          "/api/results": lambda q: results(), "/api/verify": lambda q: verify()}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(Path(__file__).parent), **kw)

    def log_message(self, fmt, *args):
        if args and "/api/" in str(args[0]):
            sys.stderr.write("  " + (fmt % args) + "\n")

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.path = "/index.html"
            return super().do_GET()
        if url.path not in ROUTES:
            return super().do_GET()
        try:
            with LOCK:
                body, code = ROUTES[url.path](parse_qs(url.query)), 200
        except Exception as e:  # report failures to the page instead of crashing
            body, code = {"error": f"{type(e).__name__}: {e}"}, 400
        data = json.dumps(_clean(body), allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print(f"Dashboard running at {url}  (Ctrl+C to stop)", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
