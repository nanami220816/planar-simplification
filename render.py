"""Render preview images of meshes / point clouds from several viewpoints."""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d


def load(path: Path):
    m = o3d.io.read_triangle_mesh(str(path))
    if len(m.triangles) > 0:
        m.compute_vertex_normals()
        return m
    return o3d.io.read_point_cloud(str(path))


def render(paths: list[Path], out: Path, views=("iso", "top", "inside")) -> None:
    geoms = [load(p) for p in paths]
    bb = geoms[0].get_axis_aligned_bounding_box()
    for g in geoms[1:]:
        bb += g.get_axis_aligned_bounding_box()
    c, ext = bb.get_center(), bb.get_extent()
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=1280, height=900, visible=False)
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.point_size = 2.0
    opt.mesh_show_back_face = True
    opt.background_color = np.array([1, 1, 1])
    for name in views:
        ctr = vis.get_view_control()
        if name == "iso":
            front, up, zoom = [1, -1, 1.2], [0, 0, 1], 0.7
        elif name == "top":
            front, up, zoom = [0, 0, 1], [0, 1, 0], 0.7
        else:  # from below the ceiling looking down at an angle, camera inside
            front, up, zoom = [-0.4, -1, 0.6], [0, 0, 1], 0.35
        ctr.set_lookat(c)
        ctr.set_front(front)
        ctr.set_up(up)
        ctr.set_zoom(zoom)
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(out.with_name(f"{out.stem}_{name}.png")), do_render=True)
    vis.destroy_window()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    render([Path(p) for p in sys.argv[2:]], out)
