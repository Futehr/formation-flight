"""Vectorised geometry on the sphere and in the planar (equirectangular) projection."""
import numpy as np

from .airports import LAT0, R_EARTH


def xy_to_ll(xy):
    """Planar km (..., 2) -> (lat, lon) degrees (..., 2). Inverse of airports.project."""
    xy = np.asarray(xy, float)
    lat = np.rad2deg(xy[..., 1] / R_EARTH)
    lon = np.rad2deg(xy[..., 0] / (R_EARTH * np.cos(LAT0)))
    return np.stack([lat, lon], axis=-1)


def ll_to_xy(ll):
    ll = np.asarray(ll, float)
    x = R_EARTH * np.deg2rad(ll[..., 1]) * np.cos(LAT0)
    y = R_EARTH * np.deg2rad(ll[..., 0])
    return np.stack([x, y], axis=-1)


def gc_dist(a, b):
    """Great-circle (haversine) distance in km between (lat, lon) arrays (..., 2)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    p1, p2 = np.deg2rad(a[..., 0]), np.deg2rad(b[..., 0])
    dp, dl = p2 - p1, np.deg2rad(b[..., 1] - a[..., 1])
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def plan_dist(a, b):
    """Euclidean distance between planar points (..., 2)."""
    return np.linalg.norm(np.asarray(a, float) - np.asarray(b, float), axis=-1)


def slerp(a, b, f):
    """Point at fraction f along the great circle a -> b (degrees)."""
    def vec(ll):
        p, l = np.deg2rad(ll[0]), np.deg2rad(ll[1])
        return np.array([np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)])
    A, B = vec(a), vec(b)
    w = np.arccos(np.clip(A @ B, -1, 1))
    if w < 1e-12:
        return np.asarray(a, float)
    v = (np.sin((1 - f) * w) * A + np.sin(f * w) * B) / np.sin(w)
    return np.array([np.rad2deg(np.arcsin(v[2])), np.rad2deg(np.arctan2(v[1], v[0]))])


def ll_to_vec(ll):
    """(lat, lon) degrees (..., 2) -> 3-D points on the sphere of radius R_EARTH (..., 3).

    Euclidean distances between these points are chord lengths 2R sin(theta/2), a monotone
    function of the great-circle distance. The convex join/split surrogate is solved in
    this space, where great circles are planar sections - much closer to the sphere than
    any map projection.
    """
    ll = np.asarray(ll, float)
    p, l = np.deg2rad(ll[..., 0]), np.deg2rad(ll[..., 1])
    return R_EARTH * np.stack([np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)], axis=-1)


def vec_to_ll(v):
    """3-D point(s) (..., 3) -> (lat, lon) of their radial projection onto the sphere."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.stack([np.rad2deg(np.arcsin(np.clip(v[..., 2], -1, 1))),
                     np.rad2deg(np.arctan2(v[..., 1], v[..., 0]))], axis=-1)
