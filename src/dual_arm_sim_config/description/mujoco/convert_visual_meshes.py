#!/usr/bin/env python3
"""One-time (re-run only if the UR type changes) conversion of
ur_description's real visual meshes (.dae/COLLADA, detailed but not
MuJoCo-loadable) into decimated .obj files MuJoCo can actually use.

Why this exists: MuJoCo has no COLLADA support at all, only ur_description's
lower-fidelity COLLISION meshes (.stl) are directly loadable, so an earlier
pass pointed both <visual> and <collision> URDF tags at the same .stl --
functional, but the viewer then shows the blocky collision hull instead of
the real UR10e shape. Converting the actual visual .dae files (via trimesh
+ pycollada) restores proper visual fidelity while keeping the lightweight
.stl for collision, matching normal MuJoCo practice (separate visual/
collision geometry).

The raw COLLADA source is far denser than needed for real-time rendering
(shoulder.dae alone was ~84k vertices / 30k faces, upperarm ~115k/41k --
1.5-14MB per part, 42MB total across just 7 parts). Decimated via open3d's
quadric decimation to a few thousand faces per part (~1.1MB total), which
preserves the smooth curved-surface look at a sane render/file-size cost.

Usage: python3 convert_visual_meshes.py
(needs trimesh + pycollada + open3d in that venv; `pip install trimesh
pycollada` if missing -- open3d was already present there.)
"""
import os
import numpy as np
import trimesh
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
MESHES_DIR = os.path.join(HERE, "meshes")
UR_VISUAL_DIR = "/opt/ros/jazzy/share/ur_description/meshes/ur10e/visual"

# name -> target face count after decimation.
TARGETS = {
    "base": 3000,
    "shoulder": 4000,
    "upperarm": 4000,
    "forearm": 4000,
    "wrist1": 3000,
    "wrist2": 3000,
    "wrist3": 1500,
}


def main():
    os.makedirs(MESHES_DIR, exist_ok=True)
    for name, target_faces in TARGETS.items():
        dae_path = os.path.join(UR_VISUAL_DIR, f"{name}.dae")
        scene = trimesh.load(dae_path)
        # scene.to_geometry() bakes in each sub-mesh's own scene-graph node
        # transform before merging -- required here, NOT optional: every
        # sub-mesh in these files carries an identical non-trivial
        # transform (a 0.001 unit-to-meters scale bundled with an axis
        # permutation, since the source COLLADA's up-axis convention
        # differs from URDF/MuJoCo's Z-up). Naively concatenating
        # scene.geometry.values() (raw, untransformed) skips that
        # correction entirely and produces a 1000x-oversized, wrongly-
        # oriented mesh -- confirmed by rendering it: the whole model was
        # replaced by one giant misplaced part floating disconnected above
        # the scene. Verified this path's numeric output already matches
        # ur_description's own .stl bounds (in meters) with no extra
        # scaling needed.
        merged = scene.to_geometry()

        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(merged.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(merged.faces)
        simplified = o3d_mesh.simplify_quadric_decimation(target_faces)
        simplified.remove_duplicated_vertices()
        simplified.remove_degenerate_triangles()

        out_mesh = trimesh.Trimesh(
            vertices=np.asarray(simplified.vertices),
            faces=np.asarray(simplified.triangles),
        )
        out_path = os.path.join(MESHES_DIR, f"{name}.obj")
        out_mesh.export(out_path)
        print(f"{name}: {len(merged.faces)} -> {len(out_mesh.faces)} faces, wrote {out_path}")


if __name__ == "__main__":
    main()
