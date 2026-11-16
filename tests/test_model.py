"""Validation on cases with known answers (guideline step 4)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ffp.config import DEFAULT, with_  # noqa: E402
from ffp.geometry import (solve_pair_socp, solve_pair_weiszfeld,  # noqa: E402
                          solve_pairs_mm_batch)
from ffp.planner import Candidate, match_greedy, match_milp, match_networkx, realised_saving  # noqa: E402

ETA = 0.07


def test_identical_routes_closed_form():
    """Same origin and destination: join at O, split at D, saving = eta * c_F * d,
    with the higher-burn aircraft as follower."""
    O, D = np.array([0.0, 0.0]), np.array([5000.0, 0.0])
    cL, cF = 5.2, 7.4
    g = solve_pair_socp(O, D, O, D, cL, cF, ETA, np.inf)
    assert np.allclose(g.J, O, atol=1e-2) and np.allclose(g.S, D, atol=1e-2)
    assert g.saving == pytest.approx(ETA * cF * 5000, rel=1e-6)
    w = solve_pair_weiszfeld(O, D, O, D, cL, cF, ETA)
    assert w.saving == pytest.approx(ETA * cF * 5000, rel=1e-5)


def test_parallel_routes_closed_form_join_angle():
    """Symmetric parallel routes (offset h, equal burn c). With J=(x, 0) the first-order
    condition of 2c*sqrt(x^2 + h^2/4) + c(2-eta)(L - 2x) gives cos(theta) = 1 - eta/2,
    where theta is the angle between the joining leg and the route: x* = (h/2) cot(theta)."""
    c, h, L = 6.0, 200.0, 5000.0
    g = solve_pair_socp(np.array([0, -h / 2]), np.array([L, -h / 2]), np.array([0, h / 2]),
                        np.array([L, h / 2]), c, c, ETA, np.inf)
    theta = np.arccos(1 - ETA / 2)
    x_star = (h / 2) / np.tan(theta)
    assert g.J[0] == pytest.approx(x_star, rel=1e-3) and g.J[1] == pytest.approx(0, abs=1e-2)
    assert g.S[0] == pytest.approx(L - x_star, rel=1e-3)
    # a pair that is far apart is unprofitable (negative saving) -> filtered by the planner
    far = solve_pair_socp(np.array([0, 0.]), np.array([L, 0.]), np.array([0, 3000.]),
                          np.array([L, 3000.]), c, c, ETA, np.inf)
    assert far.saving < 0


@pytest.mark.parametrize("seed", range(5))
def test_own_solvers_match_cvxpy(seed):
    rng = np.random.default_rng(seed)
    OL, OF = rng.uniform(0, 1000, 2), rng.uniform(0, 1000, 2)
    DL, DF = rng.uniform(5000, 6000, 2), rng.uniform(5000, 6000, 2)
    cL, cF = rng.uniform(5, 8, 2)
    ref = solve_pair_socp(OL, DL, OF, DF, cL, cF, ETA, np.inf).cost
    assert solve_pair_weiszfeld(OL, DL, OF, DF, cL, cF, ETA).cost == pytest.approx(ref, rel=1e-6)
    _, _, f = solve_pairs_mm_batch(OL[None], DL[None], OF[None], DF[None], np.array([cL]), np.array([cF]), ETA)
    assert f[0] == pytest.approx(ref, rel=1e-6)


def test_detour_constraint_respected():
    O1, D1 = np.array([0, 0.]), np.array([5000, 0.])
    O2, D2 = np.array([0, 800.]), np.array([5000, 800.])
    g = solve_pair_socp(O1, D1, O2, D2, 6.0, 6.0, 0.10, 0.01)
    if g is not None:
        assert g.path_lead <= 1.01 * 5000 + 1e-3 and g.path_foll <= 1.01 * 5000 + 1e-3
    free = solve_pair_socp(O1, D1, O2, D2, 6.0, 6.0, 0.10, np.inf)
    assert (g is None) or (g.saving <= free.saving + 1e-6)


def _c(i, j):
    return Candidate(i, j, True, 100.0, 10.0, 0, 0, 0, 0)


def test_matchers_on_known_graph():
    # path a-b-c-d with weights 3,4,3: optimum {ab, cd} = 6, greedy picks bc = 4
    edges = [(_c(0, 1), 3.0, (0, 0)), (_c(1, 2), 4.0, (0, 0)), (_c(2, 3), 3.0, (0, 0))]
    val = lambda ch: sum(v for _, v, _ in ch)  # noqa: E731
    assert val(match_milp(4, edges)) == pytest.approx(6.0)
    assert val(match_networkx(4, edges)) == pytest.approx(6.0)
    assert val(match_greedy(4, edges)) == pytest.approx(4.0)


def test_realised_saving_rule():
    p = with_(DEFAULT, sync_tol=10, absorb_cost=1.0, fail_penalty=5.0)
    c = _c(0, 1)
    s = realised_saving(c, np.array([0.0, 4.0, -10.0, 10.5]), p)
    assert np.allclose(s, [100, 96, 90, -15])
