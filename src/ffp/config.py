"""Central parameter set. All experiments start from DEFAULT and override fields.

DEFAULT is the full model (v2). LEGACY reproduces the first model (v1): pairs only,
planar distances, a fixed timing tolerance and no separation constraints. Every new
model component can be switched off individually, which is what the ablation study
(experiments/exp6_ablation.py) does.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Params:
    # --- aerodynamics / fuel ---------------------------------------------
    eta: float = 0.07            # fuel reduction of the first follower on the shared segment
    eta_decay: float = 1.0       # follower k gets eta * eta_decay**(k-1) (1.0 = all followers equal)
    rotate_leader: bool = False  # leader rotates (flock-style): every member gets the mean benefit
    speed_kmpm: float = 15.0     # cruise ground speed [km/min] (~900 km/h)
    # --- model structure ---------------------------------------------------
    k_max: int = 3               # max aircraft per formation (2 = pairs only)
    max_extend: int = 3000       # groups of size K>=3 are built from the best max_extend groups of size K-1
    geometry: str = "sphere"     # "sphere": great-circle distances (+ refinement), "planar": projected
    refine_sphere: bool = True   # refine join/split of selected groups on the sphere (SLSQP)
    timing: str = "slot"         # "slot": departure slots + speed control + loiter; "tolerance": v1 rule
    # --- operational constraints ------------------------------------------
    max_detour: float = 0.08     # path length <= (1+max_detour) * direct distance
    max_hold: float = 40.0       # max planned ground hold [min]
    max_delay: float = 55.0      # max planned induced arrival delay [min]
    sep_km: float = 50.0         # two rendezvous closer than this in space ...
    sep_min: float = 5.0         # ... and time are not allowed together (0 disables)
    mip_gap: float = 0.005       # stop the selection MILP within 0.5 % of the proven optimum
    mip_time_limit: float = 60.0 # seconds; the best solution found so far is used after that
    # --- timing recourse ("slot" timing) -----------------------------------
    speed_adj: float = 0.03      # cruise speed may change by +-3 % before the rendezvous
    speed_fuel_k: float = 10.0   # fuel per km multiplied by (1 + k * sigma^2) at speed factor (1+sigma)
    loiter_max: float = 10.0     # max holding at the rendezvous point [min]
    loiter_frac: float = 0.7     # holding fuel per minute as a fraction of cruise fuel per minute
    # --- timing recourse ("tolerance" timing, v1) ---------------------------
    sync_tol: float = 10.0       # timing error absorbable en route [min]
    absorb_cost: float = 15.0    # fuel to absorb 1 min of timing error [kg/min]
    # --- costs ---------------------------------------------------------------
    fail_penalty: float = 0.0    # extra cost [kg] when a formation does not fully form
    delay_cost: float = 0.0      # fuel-equivalent cost [kg] per minute of induced arrival delay
    # --- instance ------------------------------------------------------
    n_flights: int = 80
    bank_minutes: float = 180.0  # scheduled departures spread over this window
    # --- uncertainty-aware planner ----------------------------------------
    n_mc: int = 300              # residual samples per group for the expected value
    risk_aversion: float = 0.0   # >0 subtracts lambda * std of the group value


DEFAULT = Params()
LEGACY = Params(k_max=2, geometry="planar", refine_sphere=False, timing="tolerance",
                sep_km=0.0, sep_min=0.0, n_mc=400)


def with_(p: Params, **kw) -> Params:
    return replace(p, **kw)
