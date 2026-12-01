"""Exact distance between two convex point sets (Gilbert-Johnson-Keerthi).

Used instead of ``mujoco.mj_geomDistance``, which in MuJoCo 3.10 returns 0 for
some pairs that are centimetres apart.
"""
from itertools import combinations

import numpy as np

_SUBSETS = {n: [list(c) for k in range(1, n + 1) for c in combinations(range(n), k)]
            for n in range(1, 5)}


def _closest_on_simplex(points):
    """Closest point to the origin on the convex hull of up to four points."""
    best, best_norm, best_subset = None, np.inf, None
    for subset in _SUBSETS[len(points)]:
        base = points[subset[0]]
        if len(subset) == 1:
            candidate = base
        else:
            edges = points[subset[1:]] - base
            weights = np.linalg.lstsq(edges.T, -base, rcond=None)[0]
            if weights.min() < -1e-12 or weights.sum() > 1 + 1e-12:
                continue
            candidate = base + weights @ edges
        norm = candidate @ candidate
        if norm < best_norm - 1e-18:
            best, best_norm, best_subset = candidate, norm, subset
    return best, best_subset


def distance(a, b, cutoff=np.inf, tolerance=1e-6, max_iterations=100):
    """Distance between the convex hulls of vertex arrays ``a`` and ``b``.

    Returns 0.0 when they touch or overlap, and ``cutoff`` as soon as the
    distance is proven to be at least that large.
    """
    point = a[0] - b[0]
    simplex = point[None, :]
    for _ in range(max_iterations):
        norm = np.linalg.norm(point)
        if norm < tolerance:
            return 0.0
        support = a[np.argmin(a @ point)] - b[np.argmax(b @ point)]
        lower = (point @ support) / norm  # separating-plane lower bound
        if lower >= cutoff:
            return cutoff
        if norm - lower <= tolerance:
            return float(norm)
        simplex = np.vstack([simplex, support])
        point, keep = _closest_on_simplex(simplex)
        simplex = simplex[keep]
        if len(keep) == 4:  # the origin lies inside a tetrahedron
            return 0.0
    return float(np.linalg.norm(point))
