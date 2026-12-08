"""Screenshot a stage from 4 horizontal directions (to inspect wall coverage).

Usage: python side_views.py out/classroom 11_structured_mesh [04_segmentation ...]
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import polyscope as ps


def main(out_dir: str, stages: list[str]) -> None:
    sdir = Path(out_dir) / "stages"
    shot = Path(out_dir) / "screenshots"
    shot.mkdir(exist_ok=True)
    ps.init()
    ps.set_up_dir("z_up")
    ps.set_ground_plane_mode("none")
    ps.set_window_size(1600, 700)
    allv = []
    for name in stages:
        f = sdir / f"{name}.ply"
        m = o3d.io.read_triangle_mesh(str(f))
        if len(m.triangles):
            v = np.asarray(m.vertices)
            s = ps.register_surface_mesh(name, v, np.asarray(m.triangles), edge_width=1.0, back_face_policy="custom")
            if m.has_vertex_colors():
                s.add_color_quantity("c", np.asarray(m.vertex_colors), defined_on="vertices", enabled=True)
        else:
            p = o3d.io.read_point_cloud(str(f))
            v = np.asarray(p.points)
            s = ps.register_point_cloud(name, v, radius=0.0012, point_render_mode="quad")
            if p.has_colors():
                s.add_color_quantity("c", np.asarray(p.colors), enabled=True)
        allv.append(v)
    v = np.concatenate(allv)
    lo, hi = np.percentile(v, 1, 0), np.percentile(v, 99, 0)
    c = (lo + hi) / 2
    c[2] = 1.4
    r = np.linalg.norm(hi[:2] - lo[:2]) * 0.75
    tag = "+".join(s[:2] for s in stages)
    for name, d in {"from-x": (-1, 0), "from+x": (1, 0), "from-y": (0, -1), "from+y": (0, 1)}.items():
        eye = c + np.array([d[0] * r, d[1] * r, 0.3])
        ps.look_at(eye, c)
        ps.screenshot(str(shot / f"side_{tag}_{name}.png"), transparent_bg=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
