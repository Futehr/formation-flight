r"""Optimal join (J) and split (S) points for a leader/follower pair.

For leader L and follower F with burn rates c_L, c_F [kg/km] and formation benefit eta:

    min_{J,S}  c_L(|O_L-J| + |S-D_L|) + c_F(|O_F-J| + |S-D_F|) + (c_L + (1-eta) c_F)|J-S|
    s.t.       |O_k-J| + |J-S| + |S-D_k| <= (1+delta) |O_k-D_k|,   k in {L, F}

Every term is a norm of an affine map, so this is a second-order cone program (SOCP):
convex, globally solvable, with a unique optimum whenever the points are not collinear.

Two solvers are provided:
* ``solve_pair_socp``      - cvxpy/Clarabel, handles the detour constraints exactly.
* ``solve_pair_weiszfeld`` - our own block-coordinate (alternating Weiszfeld) method for the
  unconstrained problem. Its value is an upper bound on achievable savings and is used to
  prune pairs and as a warm start / cross-check for the SOCP.
"""
from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass
class PairGeometry:
    J: np.ndarray
    S: np.ndarray
    cost: float          # fuel of the pair flying in formation [kg]
    solo_cost: float     # fuel if both fly direct [kg]
    path_lead: float     # km flown by leader
    path_foll: float     # km flown by follower
    to_join_lead: float  # km from origin to J (leader)
    to_join_foll: float
    shared: float        # |J - S| km

    @property
    def saving(self) -> float:
        return self.solo_cost - self.cost


def _n(v):
    return float(np.linalg.norm(v))


def _evaluate(OL, DL, OF, DF, cL, cF, eta, J, S) -> PairGeometry:
    shared = _n(J - S)
    pl = _n(OL - J) + shared + _n(S - DL)
    pf = _n(OF - J) + shared + _n(S - DF)
    cost = cL * pl + cF * (pf - eta * shared)
    solo = cL * _n(OL - DL) + cF * _n(OF - DF)
    return PairGeometry(J, S, cost, solo, pl, pf, _n(OL - J), _n(OF - J), shared)


def solve_pair_socp(OL, DL, OF, DF, cL, cF, eta, max_detour, warm=None) -> PairGeometry | None:
    J, S = cp.Variable(2), cp.Variable(2)
    if warm is not None:
        J.value, S.value = warm
    obj = (cL * (cp.norm(OL - J) + cp.norm(S - DL)) + cF * (cp.norm(OF - J) + cp.norm(S - DF))
           + (cL + (1 - eta) * cF) * cp.norm(J - S))
    cons = []
    if np.isfinite(max_detour):
        cons = [cp.norm(OL - J) + cp.norm(J - S) + cp.norm(S - DL) <= (1 + max_detour) * _n(OL - DL),
                cp.norm(OF - J) + cp.norm(J - S) + cp.norm(S - DF) <= (1 + max_detour) * _n(OF - DF)]
    prob = cp.Problem(cp.Minimize(obj), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return None
    return _evaluate(OL, DL, OF, DF, cL, cF, eta, J.value.copy(), S.value.copy())


def _weiszfeld(points, weights, x0, iters=100, tol=1e-3):
    """Weighted Fermat-Weber point: argmin_x sum_i w_i |x - p_i|."""
    x = x0.copy()
    for _ in range(iters):
        d = np.linalg.norm(points - x, axis=1)
        near = d < 1e-9
        if near.any():  # at a data point: check optimality condition (Kuhn 1973)
            far = ~near
            g = (weights[far, None] * (x - points[far]) / d[far, None]).sum(0)
            if np.linalg.norm(g) <= weights[near].sum():
                return x
            x = x - 1e-3 * g / max(np.linalg.norm(g), 1e-12)  # step off the vertex
            continue
        w = weights / d
        x_new = (w[:, None] * points).sum(0) / w.sum()
        if np.linalg.norm(x_new - x) < tol:
            return x_new
        x = x_new
    return x


def solve_pair_weiszfeld(OL, DL, OF, DF, cL, cF, eta, iters=500, tol=1e-9) -> PairGeometry:
    """Alternating exact minimisation over J (given S) and S (given J).

    Each block subproblem is a weighted Fermat-Weber problem solved by Weiszfeld's
    algorithm. Because the joint objective is convex and each block minimisation is
    exact, objective values are monotonically non-increasing.
    """
    wJS = cL + (1 - eta) * cF
    J = (OL + OF) / 2
    S = (DL + DF) / 2
    last = np.inf
    for _ in range(iters):
        J = _weiszfeld(np.array([OL, OF, S]), np.array([cL, cF, wJS]), J)
        S = _weiszfeld(np.array([DL, DF, J]), np.array([cL, cF, wJS]), S)
        g = _evaluate(OL, DL, OF, DF, cL, cF, eta, J, S)
        if last - g.cost < tol * max(1.0, abs(last)):
            break
        last = g.cost
    return g


def best_pair_geometry(Oi, Di, ci, Oj, Dj, cj, eta, max_detour):
    """Try both leader/follower orientations; return (geometry, leader_is_i) or (None, None).

    Pruning: the unconstrained optimum (Weiszfeld) upper-bounds the constrained saving,
    so pairs with non-positive unconstrained saving are discarded without calling cvxpy.
    """
    best, lead_i = None, None
    for leader_is_i in (True, False):
        if leader_is_i:
            args = (Oi, Di, Oj, Dj, ci, cj)
        else:
            args = (Oj, Dj, Oi, Di, cj, ci)
        g = solve_pair_weiszfeld(*args, eta)
        if g.saving <= 1e-6:
            continue
        OL, DL, OF, DF = args[:4]
        ok = (g.path_lead <= (1 + max_detour) * _n(OL - DL) + 1e-6 and
              g.path_foll <= (1 + max_detour) * _n(OF - DF) + 1e-6)
        if not ok:
            g = solve_pair_socp(*args, eta, max_detour, warm=(g.J, g.S))
            if g is None or g.saving <= 1e-6:
                continue
        if best is None or g.saving > best.saving:
            best, lead_i = g, leader_is_i
    return best, lead_i


def solve_pairs_mm_batch(OL, DL, OF, DF, cL, cF, eta, iters=3000, tol=1e-10, eps=1e-6):
    """Vectorised majorise-minimise (IRLS) solver for many unconstrained pair problems.

    Each norm |u| is majorised at the current iterate by |u|^2/(2 d) + d/2, giving a
    quadratic surrogate whose minimiser solves a 2x2 linear system in (J, S). The objective
    is non-increasing (standard MM argument); ``eps`` smooths the vertex singularity.
    Arrays: points (P, 2), burns (P,). Returns J, S (P, 2) and objective (P,).
    """
    w = np.stack([cL, cF, cL + (1 - eta) * cF, cL, cF], axis=1)       # (P, 5)
    J, S = (OL + OF) / 2, (DL + DF) / 2
    last = np.full(len(OL), np.inf)
    for _ in range(iters):
        d = np.stack([np.linalg.norm(J - OL, axis=1), np.linalg.norm(J - OF, axis=1),
                      np.linalg.norm(J - S, axis=1), np.linalg.norm(S - DL, axis=1),
                      np.linalg.norm(S - DF, axis=1)], axis=1)
        f = (w * d).sum(1)
        if np.all(last - f <= tol * f):
            break
        last = f
        a = w / np.maximum(d, eps)
        A11 = a[:, 0] + a[:, 1] + a[:, 2]
        A22 = a[:, 2] + a[:, 3] + a[:, 4]
        det = (A11 * A22 - a[:, 2] ** 2)[:, None]
        b1 = a[:, [0]] * OL + a[:, [1]] * OF
        b2 = a[:, [3]] * DL + a[:, [4]] * DF
        J = (A22[:, None] * b1 + a[:, [2]] * b2) / det
        S = (a[:, [2]] * b1 + A11[:, None] * b2) / det
    return J, S, f
