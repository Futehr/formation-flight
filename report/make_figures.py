"""Extra figures for the report (run from the repository root: python report/make_figures.py).

Uses the trained models and the planned day from data/ (same as the dashboard). Writes PNGs to
report/figures/.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import common  # noqa: E402
from ffp.airports import LL, REGION  # noqa: E402
from ffp.config import DEFAULT, with_  # noqa: E402
from ffp.formation import plan_day, plan_times, simulate, solve_groups_mm  # noqa: E402
from ffp.geo import slerp  # noqa: E402

OUT = ROOT / "report" / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GREY, RED = "#2b6cb0", "#dd8a2e", "#2f855a", "#718096", "#c53030"


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------------------
def fig_pipeline():
    steps = [("Flight data", "schedule, airports,\naircraft, features", "#e8eef8"),
             ("Stage 1: delay\nprediction", r"$\hat\varepsilon_i=f_\theta(x_i)$" + "\nerror scenarios $r^{(n)}$", "#e8eef8"),
             ("Join/split\ngeometry", "SOCP per group\n" + r"$\Delta_g,\ J_g,\ S_g$", "#fdf1e3"),
             ("Departure\nslots", r"$T_g,\ h_k,\ \mathrm{slot}_k$", "#fdf1e3"),
             ("Valuation", r"$v_g=\mathbb{E}[S_g(r)]$" + "\n300 scenarios", "#e7f4ec"),
             ("Selection", "set packing MILP\n+ separation", "#e7f4ec"),
             ("Execution", "true delays\n" + r"$\rightarrow$ realised saving", "#f3e8f5")]
    fig, ax = plt.subplots(figsize=(11.5, 2.4))
    ax.axis("off")
    ax.set_xlim(0, len(steps) * 1.6)
    ax.set_ylim(0, 2.2)
    for i, (t, s, col) in enumerate(steps):
        x = i * 1.6 + 0.05
        ax.add_patch(FancyBboxPatch((x, 0.25), 1.35, 1.7, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc=col, ec="#4a5568", lw=1))
        ax.text(x + 0.675, 1.55, t, ha="center", va="center", fontsize=9.5, weight="bold")
        ax.text(x + 0.675, 0.75, s, ha="center", va="center", fontsize=8.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.6, 1.1), xytext=(x + 1.37, 1.1),
                        arrowprops=dict(arrowstyle="-|>", color="#4a5568", lw=1.2))
    save(fig, "fig_pipeline.png")


# ---------------------------------------------------------------------------
def gc_path(a, b, n=40):
    return np.array([slerp(a, b, f) for f in np.linspace(0, 1, n)])


def fig_map(rec, df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    cols = plt.cm.tab20(np.linspace(0, 1, 20))
    for ax, direction, title in zip(axes, ["EU>NA", "NA>EU"], ["Westbound (Europe to North America)",
                                                                "Eastbound (North America to Europe)"]):
        k = 0
        for r in rec:
            gs = r["gs"]
            mem = gs.members[0]
            if df["direction"].iloc[mem[0]] != direction:
                continue
            J, S = gs.J[0], gs.S[0]
            col = cols[k % 20]
            k += 1
            for m in mem:
                O, D = LL[df["origin"].iloc[m]], LL[df["dest"].iloc[m]]
                for a, b, lw, ls in ((O, J, 0.8, "-"), (J, S, 2.2, "-"), (S, D, 0.8, "-")):
                    p = gc_path(a, b)
                    ax.plot(p[:, 1], p[:, 0], ls, color=col, lw=lw, alpha=0.85)
            ax.plot(J[1], J[0], "o", ms=3.5, color=col, mec="k", mew=0.4)
            ax.plot(S[1], S[0], "s", ms=3.5, color=col, mec="k", mew=0.4)
        for code, ll in LL.items():
            ax.plot(ll[1], ll[0], "^", color="k", ms=4)
            ax.text(ll[1] + 0.8, ll[0] + 0.6, code, fontsize=6.5)
        ax.set_title(f"{title}: {k} formations", fontsize=10)
        ax.set_xlabel("longitude [deg]")
        ax.set_ylabel("latitude [deg]")
        ax.set_xlim(-102, 18)
        ax.set_ylim(22, 66)
        ax.grid(alpha=0.25)
    axes[0].plot([], [], "o", color="grey", mec="k", label="join point J")
    axes[0].plot([], [], "s", color="grey", mec="k", label="split point S")
    axes[0].plot([], [], "-", color="grey", lw=2.2, label="shared segment")
    axes[0].legend(loc="lower left", fontsize=8)
    save(fig, "fig_map_day.png")


# ---------------------------------------------------------------------------
def fig_closed_form():
    etas = np.linspace(0.01, 0.30, 30)
    L, h = 5000.0, 400.0
    O = np.array([[[0, h / 2], [0, -h / 2]]], float).repeat(len(etas), 0)
    D = np.array([[[L, h / 2], [L, -h / 2]]], float).repeat(len(etas), 0)
    c = np.ones((len(etas), 2))
    J, S, _ = solve_groups_mm(O, D, c, 2 - etas, iters=20000, tol=1e-14)
    theta_num = np.rad2deg(np.arctan2(h / 2, J[:, 0]))
    theta_cf = np.rad2deg(np.arccos(1 - etas / 2))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(etas * 100, theta_cf, "-", color=BLUE, label=r"closed form $\cos\theta=1-\eta/2$")
    ax[0].plot(etas * 100, theta_num, "o", ms=4, color=ORANGE, label="our MM solver")
    ax[0].axvline(7, color=GREY, ls=":", lw=1)
    ax[0].set_xlabel(r"formation benefit $\eta$ [%]")
    ax[0].set_ylabel(r"merge angle $\theta$ [deg]")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Symmetric parallel routes")
    ax[1].semilogy(etas * 100, np.abs(theta_num - theta_cf) + 1e-12, "o-", ms=3, color=GREEN)
    ax[1].set_xlabel(r"formation benefit $\eta$ [%]")
    ax[1].set_ylabel("absolute error [deg]")
    ax[1].set_title("Solver vs closed form")
    save(fig, "fig_closed_form.png")
    i7 = np.argmin(abs(etas - 0.07))
    print(f"   eta=7%: theta_cf={np.rad2deg(np.arccos(1-0.07/2)):.3f}, max err={np.abs(theta_num-theta_cf).max():.2e}")


# ---------------------------------------------------------------------------
def fig_mm_convergence(df, cands):
    gs = cands.sets[3]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(gs), min(200, len(gs)), replace=False)
    from ffp.geo import ll_to_vec
    m = gs.members[idx]
    O = ll_to_vec(np.array([[LL[o] for o in df["origin"].to_numpy()[row]] for row in m]))
    D = ll_to_vec(np.array([[LL[o] for o in df["dest"].to_numpy()[row]] for row in m]))
    c = gs.c[idx]
    w = (c * (1 - gs.eta[idx])).sum(1)
    hist = []
    for it in [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800]:
        _, _, f = solve_groups_mm(O, D, c, w, iters=it, tol=0)
        hist.append(f)
    _, _, fstar = solve_groups_mm(O, D, c, w, iters=20000, tol=0)
    its = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800]
    gap = np.array([(h - fstar) / fstar for h in hist])
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    ax.fill_between(its, np.percentile(gap, 10, 1) + 1e-16, np.percentile(gap, 90, 1) + 1e-16,
                    color=BLUE, alpha=0.2, label="10-90% of groups")
    ax.loglog(its, np.median(gap, 1) + 1e-16, "o-", color=BLUE, ms=3, label="median")
    ax.axhline(1e-8, color=GREY, ls=":", lw=1)
    ax.set_xlabel("MM iteration")
    ax.set_ylabel(r"relative gap $(F^{(t)}-F^\star)/F^\star$")
    ax.set_title(f"Majorise-minimise convergence ({len(idx)} triples)")
    ax.legend(fontsize=8)
    save(fig, "fig_mm_convergence.png")


# ---------------------------------------------------------------------------
def fig_timing(rec, df, p):
    # pick a triple that formed with a non-trivial hold
    pick = None
    for r in rec:
        if r["gs"].K == 3 and r["joined"].all() and r["hold"].max() > 8:
            pick = r
            break
    if pick is None:
        pick = rec[0]
    gs = pick["gs"]
    mem = gs.members[0]
    sched = df["sched"].to_numpy(float)[mem]
    eps = df["delay"].to_numpy(float)[mem]
    tau = gs.d_OJ[0] / p.speed_kmpm
    fig, ax = plt.subplots(figsize=(9, 2.9))
    t0 = sched.min() - 10
    for k in range(len(mem)):
        y = len(mem) - k
        ready = sched[k] + eps[k]
        ax.plot([sched[k], ready], [y, y], color=RED, lw=5, solid_capstyle="butt",
                label="true delay" if k == 0 else None)
        dep = pick["dep"][k]
        if dep > ready + 0.1:
            ax.plot([ready, dep], [y, y], color=GREY, lw=5, solid_capstyle="butt",
                    label="waiting for slot" if k == 0 else None)
        ax.plot([dep, dep + tau[k]], [y, y], color=BLUE, lw=5, solid_capstyle="butt",
                label="flight O to J" if k == 0 else None)
        lo, hi = dep + tau[k] / (1 + p.speed_adj), dep + tau[k] / (1 - p.speed_adj) + p.loiter_max
        ax.plot([lo, hi], [y - 0.28, y - 0.28], color=GREEN, lw=2.5, label="arrival window at J" if k == 0 else None)
        ax.plot(pick["slot"][k], y + 0.22, "v", color="k", ms=6, label="planned slot" if k == 0 else None)
        ax.text(t0 - 2, y, f"{df['flight_id'].iloc[mem[k]]} ({df['origin'].iloc[mem[k]]})", ha="right", va="center", fontsize=8)
    ax.axvline(pick["T"], color=ORANGE, ls="--", lw=1.2, label=r"planned meeting $T_g$")
    ax.axvline(pick["tstar"], color="k", ls=":", lw=1.2, label=r"actual meeting $t^\star$")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ticks = np.arange(np.floor(t0 / 30) * 30, pick["T"] + 31, 30)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(t // 60) % 24:02d}:{int(t % 60):02d}" for t in ticks])
    ax.set_xlabel("time [UTC]")
    ax.set_xlim(t0, max(pick["T"], pick["tstar"]) + 25)
    ax.set_ylim(0.4, len(mem) + 0.7)
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False)
    save(fig, "fig_timing_example.png")
    return pick


# ---------------------------------------------------------------------------
def fig_scenarios(df, cands, model, p):
    rng = np.random.default_rng(1)
    eps_hat = model.predict(df)
    sched = df["sched"].to_numpy(float)
    gs = cands.sets[2]
    T, hold, slot = plan_times(gs, sched, eps_hat, p)
    ok = np.flatnonzero((hold.max(1) <= p.max_hold) & (gs.saving > 0))
    R = model.sample_residuals(df, 300, rng)
    sv = simulate(gs.take(ok), sched, eps_hat[:, None] + R, T[ok], hold[ok], slot[ok], p)
    det = simulate(gs.take(ok), sched, eps_hat[:, None], T[ok], hold[ok], slot[ok], p)[:, 0]
    mean, succ = sv.mean(1), (sv > 0.5 * det[:, None]).mean(1)
    # similar planned value, different reliability
    big = det > np.percentile(det, 70)
    risky = ok_i = np.flatnonzero(big)[np.argmin(succ[big])]
    safe = np.flatnonzero(big)[np.argmax(mean[big])]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    bins = np.linspace(min(sv[risky].min(), sv[safe].min()), max(sv[risky].max(), sv[safe].max(), det[risky], det[safe]) * 1.02, 40)
    for i, col, lab in ((risky, RED, "risky pair"), (safe, GREEN, "reliable pair")):
        ax.hist(sv[i], bins=bins, alpha=0.55, color=col, label=f"{lab}: deterministic {det[i]:.0f} kg, expected {mean[i]:.0f} kg")
        ax.axvline(mean[i], color=col, lw=1.5)
        ax.axvline(det[i], color=col, ls="--", lw=1.2)
    ax.set_xlabel(r"realised saving $S_g(r^{(n)})$ of the pair [kg]")
    ax.set_ylabel("scenarios (of 300)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("300 delay scenarios: solid = expected value, dashed = deterministic value", fontsize=9.5)
    save(fig, "fig_scenarios.png")
    print(f"   risky: det={det[risky]:.0f} exp={mean[risky]:.0f}; safe: det={det[safe]:.0f} exp={mean[safe]:.0f}")


def main():
    fig_pipeline()
    fig_closed_form()
    models = {m.name: m for m in common.trained_models()}
    model = models["GBM (squared loss)"]
    p = DEFAULT
    date = common.eval_dates()[0]
    df, cands = common.candidates(p, date)
    print("day", date, "flights", len(df), {K: len(g) for K, g in cands.sets.items()})
    eps_hat = model.predict(df)
    summ, rec = plan_day(df, cands, p, eps_hat, "expected", model, np.random.default_rng(0))
    print({k: summ[k] for k in ("saving_pct", "n_groups", "n_in_formation", "groups_by_size",
                                "success_rate", "candidate_edges", "separation_conflicts")})
    fig_map(rec, df)
    fig_timing(rec, df, p)
    fig_mm_convergence(df, cands)
    fig_scenarios(df, cands, model, p)


if __name__ == "__main__":
    main()
