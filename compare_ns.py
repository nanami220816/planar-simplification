"""Compare NON-STRUCTURED meshes of several runs against their filtered NON-STRUCTURED points.

accuracy     = mean distance mesh-surface samples -> points   (is the surface where the data is?)
completeness = mean distance points -> mesh                    (is the data covered by the surface?)
Usage: python compare_ns.py out/classroom out/classroom_tsdf
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def stage(run: Path, name: str) -> Path:
    st = json.loads((run / "stages" / "stages.json").read_text())
    return run / "stages" / [s["file"] for s in st if s["name"] == name][0]


print("run | method | ns_faces | accuracy_m | completeness_m | complete@5cm")
for r in sys.argv[1:]:
    run = Path(r)
    rep = json.loads((run / "report.json").read_text())
    pts = np.asarray(o3d.io.read_point_cloud(str(stage(run, "nonstructured_points_filtered"))).points)
    mesh = o3d.io.read_triangle_mesh(str(run / "nonstructured_mesh.ply"))
    samp = np.asarray(mesh.sample_points_uniformly(200_000).points)
    acc = cKDTree(pts).query(samp)[0]
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    comp = sc.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()
    method = rep.get("params", {}).get("ns_method", "poisson")
    print(f"{run.name} | {method} | {len(mesh.triangles)} | {acc.mean():.3f} | {comp.mean():.3f} | {(comp < 0.05).mean():.3f}")
