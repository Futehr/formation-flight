"""Central parameter set. All experiments start from DEFAULT and override fields."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Params:
    # --- aerodynamics / fuel ---------------------------------------------
    eta: float = 0.07            # follower fuel-burn reduction on formation segment
    speed_kmpm: float = 15.0     # cruise ground speed [km/min] (~900 km/h)
    # --- operational constraints ------------------------------------------
    max_detour: float = 0.08     # path length <= (1+max_detour) * direct distance
    max_hold: float = 40.0       # max planned ground hold [min]
    max_delay: float = 55.0      # max planned extra delay = hold + detour time [min]
    sync_tol: float = 10.0       # timing error absorbable en route [min]
    absorb_cost: float = 15.0    # fuel to absorb 1 min of timing error [kg/min]
    fail_penalty: float = 0.0    # extra fuel-equivalent cost of a failed rendezvous [kg]
    # --- instance ------------------------------------------------------
    n_flights: int = 80
    bank_minutes: float = 180.0  # scheduled departures spread over this window
    # --- uncertainty-aware planner ----------------------------------------
    n_mc: int = 400              # residual samples per pair for P(success)
    risk_aversion: float = 0.0   # >0 subtracts lambda * std of pair value


DEFAULT = Params()


def with_(p: Params, **kw) -> Params:
    return replace(p, **kw)
