"""Clearance checks over every pair of collision geometries in the cell."""
from itertools import combinations

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from . import gjk
from .description import cell_urdf, structural_pairs


def is_pad_cube(pair) -> bool:
    return "cube_link" in pair and any(name.endswith("_pad_link") for name in pair)


def _local_vertices(model, geom):
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        sx, sy, sz = model.geom_size[geom]
        return np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        points = model.mesh_vert[start:start + count].astype(float)
        return points[ConvexHull(points).vertices]
    raise NotImplementedError(f"collision geometry type {kind}")


class ClearanceChecker:
    """Minimum distance per link pair, independent of MuJoCo's contact filters.

    Meshes are treated as their convex hulls, which can only under-estimate a
    clearance. ``ignore`` is a set of frozensets of link names that are never
    compared; by default only the structural pairs of the kinematic tree.
    """

    def __init__(self, cell, ignore=None):
        self.cell = cell
        m = cell.model
        if ignore is None:
            ignore = set(structural_pairs(cell_urdf("fixed")))
        floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        solid = [g for g in range(m.ngeom)
                 if g != floor and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.pairs = []
        for g1, g2 in combinations(solid, 2):
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if b1 == b2:
                continue
            names = frozenset((cell.body_name(b1), cell.body_name(b2)))
            if names not in ignore:
                self.pairs.append((g1, g2, names))
        self._g1 = np.array([p[0] for p in self.pairs])
        self._g2 = np.array([p[1] for p in self.pairs])
        self._vertices = {g: _local_vertices(m, g) for g in solid}
        # Local axis-aligned box of each geometry, for a fast first rejection.
        self._box_center = np.zeros((m.ngeom, 3))
        self._box_half = np.zeros((m.ngeom, 3))
        for g, v in self._vertices.items():
            self._box_center[g] = (v.max(0) + v.min(0)) / 2
            self._box_half[g] = (v.max(0) - v.min(0)) / 2

    def distances(self, q, cube_center=None, cutoff=0.05) -> dict:
        """{frozenset(link, link): distance} for every pair closer than ``cutoff``.

        A distance of 0.0 means the two links touch or overlap.
        """
        d = self.cell.scratch(q, cube_center)
        rotation = d.geom_xmat.reshape(-1, 3, 3)
        center = d.geom_xpos + np.einsum("nij,nj->ni", rotation, self._box_center)
        half = np.einsum("nij,nj->ni", np.abs(rotation), self._box_half)
        gap = (np.abs(center[self._g1] - center[self._g2]) - half[self._g1] - half[self._g2]).max(1)

        world = {}

        def vertices(g):
            if g not in world:
                world[g] = self._vertices[g] @ rotation[g].T + d.geom_xpos[g]
            return world[g]

        closest = {}
        for index in np.flatnonzero(gap < cutoff):
            g1, g2, names = self.pairs[index]
            limit = closest.get(names, cutoff)
            if limit <= 0.0:
                continue
            value = gjk.distance(vertices(g1), vertices(g2), cutoff=limit)
            if value < limit:
                closest[names] = value
        return closest
