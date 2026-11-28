"""Validation of model v2 (groups, sphere, slot timing, separation)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ffp import formation as F  # noqa: E402
from ffp import planner as P1  # noqa: E402
from ffp.config import DEFAULT, LEGACY, with_  # noqa: E402
from ffp.synth import sample_instance  # noqa: E402
from ffp.geo import gc_dist, ll_to_vec, vec_to_ll  # noqa: E402


def test_position_etas_rearrangement_and_rotation():
    p = with_(DEFAULT, eta=0.08, eta_decay=0.5)
    e = F.position_etas(np.array([5.0, 7.0, 6.0]), p)
    # smallest burner leads (0); largest burner gets the first follower slot (eta)
    assert np.allclose(e, [0.0, 0.08, 0.04])
    e = F.position_etas(np.array([5.0, 7.0, 6.0]), p, np.array([True, False, True]))
    assert np.allclose(e, [0.0, 0.0, 0.08])          # absent member; 2-group: 5 leads, 6 follows
    r = F.position_etas(np.array([5.0, 7.0, 6.0]), with_(p, rotate_leader=True))
    assert np.allclose(r, (0.08 + 0.04) / 3)


def test_rearrangement_is_optimal_by_enumeration():
    from itertools import permutations
    p = with_(DEFAULT, eta=0.07, eta_decay=0.6)
    c = np.array([6.1, 5.2, 7.4, 5.9])
    pos = [0.0, 0.07, 0.042, 0.0252]
    best = max(sum(c[k] * pos[i] for i, k in enumerate(perm)) for perm in permutations(range(4)))
    assert (c * F.position_etas(c, p)).sum() == pytest.approx(best)


def test_group_mm_matches_cvxpy_for_three_aircraft():
    import cvxpy as cp
    rng = np.random.default_rng(3)
    O, D = rng.uniform(0, 800, (3, 2)), rng.uniform(5000, 6000, (3, 2))
    c = np.array([5.2, 6.0, 7.4])
    w = (c * (1 - F.position_etas(c, DEFAULT))).sum()
    J, S = cp.Variable(2), cp.Variable(2)
    obj = sum(c[k] * (cp.norm(O[k] - J) + cp.norm(S - D[k])) for k in range(3)) + w * cp.norm(J - S)
    ref = cp.Problem(cp.Minimize(obj)).solve(solver=cp.CLARABEL)
    _, _, f = F.solve_groups_mm(O[None], D[None], c[None], np.array([w]))
    assert f[0] == pytest.approx(ref, rel=1e-6)


def test_identical_routes_on_sphere_closed_form():
    """Three aircraft on the same route: J = origin, S = destination, saving = eta * (sum of followers' c) * d."""
    p = with_(DEFAULT, eta=0.07)
    O, D = np.array([51.47, -0.45]), np.array([40.64, -73.78])
    Oll, Dll = np.tile(O, (1, 3, 1)), np.tile(D, (1, 3, 1))
    c = np.array([[5.2, 6.0, 7.4]])
    gs, _ = F._build(p, np.array([[0, 1, 2]]), ll_to_vec(Oll[0]), ll_to_vec(Dll[0]), Oll[0], Dll[0], c[0])
    d = gc_dist(O, D)
    assert gs.saving[0] == pytest.approx(0.07 * (6.0 + 7.4) * d, rel=1e-4)


def test_chord_space_roundtrip():
    ll = np.array([[51.47, -0.45], [40.64, -73.78]])
    assert np.allclose(vec_to_ll(ll_to_vec(ll)), ll)


def _pair_groupset(K=2, dOJ=1500.0):
    return F.GroupSet(K, np.array([[0, 1]]), np.zeros((1, 2)), np.zeros((1, 2)),
                      np.array([[dOJ, dOJ]]), np.array([4000.0]), np.array([[300.0, 300.0]]),
                      np.array([[4300.0, 4300.0]]), np.array([[5800.0, 5800.0]]),  # no detour
                      np.array([[6.0, 6.0]]), np.array([[0.0, 0.07]]), np.array([0.0]))


@pytest.mark.parametrize("late,joined", [(0.0, True), (2.5, True), (25.0, False)])
def test_slot_timing_recourse(late, joined):
    """Speed control (+-3 % over 100 min = +-3 min) plus 10 min loiter absorb small delays only."""
    p = with_(DEFAULT, delay_cost=0.0, fail_penalty=0.0)
    gs = _pair_groupset()
    sched = np.array([0.0, 0.0])
    eps_hat = np.array([0.0, 0.0])
    T, hold, slot = F.plan_times(gs, sched, eps_hat, p)
    s, info = F.simulate(gs, sched, np.array([[0.0], [late]]), T, hold, slot, p, detail=True)
    assert bool(info["joined"][0, :, 0].all()) == joined
    full = 6.0 * 0.07 * 4000.0
    if late == 0.0:
        assert s[0, 0] == pytest.approx(full)
    elif joined:
        assert 0 < s[0, 0] < full                        # small fuel cost for speed changes
    else:
        assert s[0, 0] <= 0                              # no formation benefit; detour (if any) wasted


def test_planned_hold_absorbs_lateness_for_free():
    """A flight planned to wait 20 min at the gate can be up to 20 min late without any cost."""
    p = DEFAULT
    gs = _pair_groupset()
    sched = np.array([0.0, 20.0])                        # flight 0 is planned to hold 20 min
    T, hold, slot = F.plan_times(gs, sched, np.zeros(2), p)
    assert hold[0, 0] == pytest.approx(20.0)
    s, info = F.simulate(gs, sched, np.array([[15.0], [0.0]]), T, hold, slot, p, detail=True)
    assert info["joined"][0, :, 0].all() and s[0, 0] == pytest.approx(6.0 * 0.07 * 4000.0)


def test_separation_conflict_enforced():
    z2, z = np.zeros((2, 2)), np.zeros(2)
    gs = F.GroupSet(2, np.array([[0, 1], [2, 3]]), np.array([[50.0, -30.0], [50.1, -30.0]]), z2,
                    z2, z, z2, z2, z2, np.ones((2, 2)), z2, z)
    cands = F.Candidates({2: gs})
    edges = [(2, 0, 10.0, 100.0), (2, 1, 9.0, 102.0)]
    conf = F.conflicts(cands, edges, DEFAULT)
    assert conf == [(0, 1)]
    assert len(F.select_milp(4, cands, edges, conf)) == 1
    assert len(F.select_milp(4, cands, edges, [])) == 2


def test_legacy_flags_reproduce_v1():
    p = with_(LEGACY, n_flights=30)
    df = sample_instance(p, 7)
    eps_hat = df["delay"].to_numpy() * 0.8
    r1, _ = P1.plan_and_execute(df, P1.candidate_pairs(df, p), p, eps_hat, "deterministic")
    r2, _ = F.plan_day(df, F.candidate_groups(df, p), p, eps_hat, "deterministic")
    assert r2["saving_kg"] == pytest.approx(r1["saving_kg"], rel=1e-3)
    assert r2["n_groups"] == r1["n_pairs"]
