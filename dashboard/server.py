"""Local service for the formation-flight dashboard (Lab-5 style architecture).

    python dashboard/server.py            -> http://localhost:8000

The HTML page (dashboard/index.html) calls this service; every number shown in the
dashboard is computed here by the project's own pipeline (src/ffp) - nothing is mocked.

Endpoints (all GET, JSON):
    /api/meta                 models, planners, matchers and default parameters
    /api/plan?...             plan one day and fly it with the true delays
    /api/compare?...          run every predictor x planner (+ oracle) on the same day
    /api/results              saved experiment tables from results/ (E1-E5)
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

from common import trained_models  # noqa: E402
from ffp.airports import AIRCRAFT, AIRPORTS, CONGESTION, EUROPE, XY, unproject  # noqa: E402
from ffp.config import DEFAULT, with_  # noqa: E402
from ffp.data import sample_instance  # noqa: E402
from ffp.geometry import solve_pair_socp, solve_pair_weiszfeld, solve_pairs_mm_batch  # noqa: E402
from ffp.planner import MATCHERS, candidate_pairs, execute, pair_values, realised_saving  # noqa: E402

PORT = int(os.environ.get("PORT", 8000))
LOCK = threading.Lock()  # sklearn/cvxpy calls are serialised
print("Loading trained delay models (first start trains them, ~1 min)...", flush=True)
MODELS = {m.name: m for m in trained_models()}
CAND_CACHE: dict = {}

PARAM_SPEC = {  # name: (type, min, max)
    "eta": (float, 0.0, 0.3), "sync_tol": (float, 0.5, 60), "fail_penalty": (float, 0, 50000),
    "max_delay": (float, 0, 240), "max_hold": (float, 0, 240), "max_detour": (float, 0.0, 0.5),
    "absorb_cost": (float, 0, 200), "n_flights": (int, 4, 200), "risk_aversion": (float, 0, 5),
}


def _params(q):
    kw = {}
    for k, (typ, lo, hi) in PARAM_SPEC.items():
        if k in q:
            v = typ(q[k][0])
            if not (lo <= v <= hi):
                raise ValueError(f"{k}={v} outside [{lo}, {hi}]")
            kw[k] = v
    return with_(DEFAULT, **kw)


def _instance(p, seed):
    key = (seed, p.n_flights, p.eta, p.max_detour, p.bank_minutes)
    if key not in CAND_CACHE:
        if len(CAND_CACHE) > 50:
            CAND_CACHE.clear()
        df = sample_instance(p, seed)
        CAND_CACHE[key] = (df, candidate_pairs(df, p))
    return CAND_CACHE[key]


def _ll(xy):
    lat, lon = unproject(xy)
    return [round(lat, 4), round(lon, 4)]


def _run(df, cands, p, model_name, mode, matcher, seed):
    if mode == "oracle":
        eps_hat, plan_mode, model = df["delay"].to_numpy(), "deterministic", None
    else:
        model = MODELS[model_name]
        eps_hat, plan_mode = model.predict(df), mode
    edges = pair_values(cands, df, eps_hat, p, plan_mode, model, np.random.default_rng(seed))
    chosen = MATCHERS[matcher](len(df), edges)
    return eps_hat, edges, chosen, execute(chosen, df, eps_hat, p)


def plan(q):
    p = _params(q)
    seed = int(q.get("seed", ["1000"])[0])
    model_name = q.get("model", ["GBM (absolute loss)"])[0]
    mode = q.get("mode", ["expected"])[0]
    matcher = q.get("matcher", ["milp"])[0]
    if mode not in ("deterministic", "expected", "oracle"):
        raise ValueError("mode must be deterministic, expected or oracle")
    if model_name not in MODELS and mode != "oracle":
        raise ValueError(f"unknown model {model_name}")
    if matcher not in MATCHERS:
        raise ValueError(f"unknown matcher {matcher}")
    t0 = time.perf_counter()
    df, cands = _instance(p, seed)
    eps_hat, edges, chosen, summary = _run(df, cands, p, model_name, mode, matcher, seed)
    _, _, _, oracle = _run(df, cands, p, model_name, "oracle", "milp", seed)
    eps = df["delay"].to_numpy()
    paired = set()
    pairs = []
    for c, v, h in chosen:
        m = float((eps[c.i] - eps_hat[c.i]) - (eps[c.j] - eps_hat[c.j]))
        ok = abs(m) <= p.sync_tol
        lead, foll = (c.i, c.j) if c.lead_is_i else (c.j, c.i)
        paired |= {c.i, c.j}
        pairs.append({
            "i": c.i, "j": c.j, "leader": int(lead), "follower": int(foll),
            "J": _ll(c.J), "S": _ll(c.S), "value_kg": round(float(v), 1),
            "saving_if_ok_kg": round(c.saving, 1), "fail_loss_kg": round(c.fail_loss, 1),
            "hold_i": round(h[0], 1), "hold_j": round(h[1], 1),
            "mismatch_min": round(m, 1), "success": bool(ok),
            "realised_kg": round(float(realised_saving(c, m, p)), 1),
        })
    flights = []
    for k, r in enumerate(df.itertuples()):
        flights.append({
            "id": k, "origin": r.origin, "dest": r.dest, "direction": r.direction,
            "aircraft": r.aircraft, "airline": r.airline, "sched_min": round(r.sched, 1),
            "weather": round(r.weather, 2), "pred_delay": round(float(eps_hat[k]), 1),
            "true_delay": round(float(eps[k]), 1), "dist_km": round(r.dist), "paired": k in paired,
            "o": AIRPORTS[r.origin], "d": AIRPORTS[r.dest],
        })
    solo_kg = float((df["burn"] * df["dist"]).sum())
    return {
        "params": {**p.__dict__, "seed": seed, "model": model_name, "mode": mode, "matcher": matcher},
        "summary": {**summary, "solo_fuel_kg": solo_kg, "candidates": len(cands), "feasible_edges": len(edges)},
        "oracle": oracle, "pairs": pairs, "flights": flights,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def compare(q):
    p = _params(q)
    seed = int(q.get("seed", ["1000"])[0])
    df, cands = _instance(p, seed)
    rows = []
    for name in MODELS:
        for mode in ("deterministic", "expected"):
            r = _run(df, cands, p, name, mode, "milp", seed)[3]
            rows.append({"model": name, "mode": mode, **r})
    rows.append({"model": "oracle (true delays)", "mode": "oracle", **_run(df, cands, p, None, "oracle", "milp", seed)[3]})
    return {"seed": seed, "rows": rows}


def _csv(name):
    f = ROOT / "results" / name
    if not f.exists():
        return None
    return json.loads(pd.read_csv(f).to_json(orient="records"))


def results():
    return {n: _csv(f) for n, f in {
        "e1": "e1_prediction_metrics.csv", "e2": "e2_decision_summary.csv", "e3": "e3_sensitivity.csv",
        "e4_sub": "e4_subproblem_solvers.csv", "e4_match": "e4_matching_summary.csv",
        "e5": "e5_alpha_sweep.csv", "e5_test": "e5_test.csv"}.items()}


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
    vals = {k: sum(v for _, v, _ in f(4, edges)) for k, f in MATCHERS.items()}
    out.append({"check": "Matching on path a-b-c-d (3, 4, 3)", "expected": "exact = 6, greedy = 4",
                "computed": ", ".join(f"{k} = {v:g}" for k, v in vals.items()),
                "pass": bool(vals["milp"] == 6 and vals["networkx"] == 6 and vals["greedy"] == 4)})
    return {"checks": out}


def meta():
    return {"models": list(MODELS), "modes": ["deterministic", "expected", "oracle"], "matchers": list(MATCHERS),
            "defaults": DEFAULT.__dict__, "param_spec": {k: [lo, hi] for k, (_, lo, hi) in PARAM_SPEC.items()},
            "airports": {k: {"latlon": v, "region": "EU" if k in EUROPE else "NA", "congestion": CONGESTION[k]}
                         for k, v in AIRPORTS.items()},
            "aircraft": AIRCRAFT}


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
