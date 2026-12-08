"""Wall-coverage metrics for pipeline outputs.

perimeter coverage: fraction of the floor polygon boundary that has a wall within 0.15 m (XY)
wall area: total area of vertical faces in the structured mesh

Usage: python analyze.py out/run1 out/run2 ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import shapely
from shapely.geometry import LineString, Polygon


def load(path: Path):
    m = o3d.io.read_triangle_mesh(str(path))
    return np.asarray(m.vertices), np.asarray(m.triangles)


def analyze(run: Path, tol: float = 0.15) -> dict:
    sd = run / "stages"
    meta = {s["name"]: s["file"] for s in json.loads((sd / "stages.json").read_text(encoding="utf-8"))}
    wv, wt = load(sd / meta.get("walls_snapped", meta["walls_vertex_translation"]))
    walls = []
    for k in range(0, len(wt), 2):  # 2 triangles per wall rectangle, corners 0..3
        c = wv[wt[k][0]: wt[k][0] + 4]
        walls.append(LineString(c[:2, :2]))
    hv, ht = load(sd / meta["ceiling_floor_clipped"]) if "ceiling_floor_clipped" in meta else (np.zeros((0, 3)), [])
    floor_polys = []
    for tri in ht:
        p = hv[tri]
        if abs(p[:, 2].mean()) < 0.3:
            floor_polys.append(Polygon(p[:, :2]))
    rep = json.loads((run / "report.json").read_text(encoding="utf-8"))
    out = {"run": run.name, "walls": len(walls), "faces_structured": rep["faces"]["structured"],
           "rmse_struct_m": rep["rmse_m"]["structured_points_to_structured_mesh"],
           "rmse_all_m": rep["rmse_m"]["all_points_to_scene_mesh"]}
    sm = o3d.io.read_triangle_mesh(str(run / "structured_mesh.ply"))
    sm.compute_triangle_normals()
    v, t, n = np.asarray(sm.vertices), np.asarray(sm.triangles), np.asarray(sm.triangle_normals)
    a = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    out["wall_area_m2"] = float(a[np.abs(n[:, 2]) < 0.2].sum())
    if floor_polys and walls:
        fu = shapely.unary_union(floor_polys).buffer(0.01).buffer(-0.01)
        boundary = fu.boundary
        L = boundary.length
        samples = [boundary.interpolate(d) for d in np.arange(0, L, 0.05)]
        wall_u = shapely.unary_union(walls)
        covered = np.array([s.distance(wall_u) < tol for s in samples])
        out["floor_area_m2"] = float(fu.area)
        out["perimeter_m"] = float(L)
        out["perimeter_coverage"] = float(covered.mean())
    return out


if __name__ == "__main__":
    rows = [analyze(Path(p)) for p in sys.argv[1:]]
    keys = ["run", "walls", "wall_area_m2", "perimeter_coverage", "floor_area_m2", "faces_structured",
            "rmse_struct_m", "rmse_all_m"]
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(f"{r.get(k, float('nan')):.3f}" if isinstance(r.get(k), float) else str(r.get(k, "-")) for k in keys))
