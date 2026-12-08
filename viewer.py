"""Polyscope viewer for the pipeline stages saved in <out>/stages.

Usage: python viewer.py out/classroom

UI
  - Stage list: checkbox to toggle each stage, [solo] to show only that stage
  - Left/Right arrow keys or Prev/Next buttons: step through stages (solo mode)
  - Point radius slider
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import polyscope as ps
import polyscope.imgui as psim


def load_stage(path: Path, kind: str):
    if kind == "mesh":
        m = o3d.io.read_triangle_mesh(str(path))
        v = np.asarray(m.vertices)
        f = np.asarray(m.triangles)
        c = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
        return v, f, c
    p = o3d.io.read_point_cloud(str(path))
    return np.asarray(p.points), None, np.asarray(p.colors) if p.has_colors() else None


BOUNDS: dict = {}


def _center(st) -> np.ndarray:
    lo, hi = BOUNDS[st.get_name()]
    return (lo + hi) / 2


def _eye(st, d) -> np.ndarray:
    lo, hi = BOUNDS[st.get_name()]
    d = np.asarray(d, float)
    return _center(st) + d / np.linalg.norm(d) * np.linalg.norm(hi - lo) * 0.95


def main(out_dir: str, shots: bool = False) -> None:
    stage_dir = Path(out_dir) / "stages"
    meta = json.loads((stage_dir / "stages.json").read_text(encoding="utf-8"))

    ps.init()
    ps.set_up_dir("z_up")
    ps.set_front_dir("neg_y_front")
    ps.set_ground_plane_mode("shadow_only")
    ps.set_program_name(f"planar-simplification: {out_dir}")

    structs = []
    for s in meta:
        v, f, c = load_stage(stage_dir / s["file"], s["kind"])
        label = s["file"][:-4]
        BOUNDS[label] = (np.percentile(v, 1, 0), np.percentile(v, 99, 0)) if len(v) else (np.zeros(3), np.ones(3))
        if s["kind"] == "mesh":
            st = ps.register_surface_mesh(label, v, f, enabled=False, edge_width=1.0, back_face_policy="identical")
            if c is not None and len(c):
                st.add_color_quantity("color", c, defined_on="vertices", enabled=True)
        else:
            st = ps.register_point_cloud(label, v, enabled=False, radius=0.0012, point_render_mode="quad")
            if c is not None and len(c):
                st.add_color_quantity("color", c, enabled=True)
        structs.append(st)

    state = {"cur": len(meta) - 1, "radius": 0.0012, "edges": True}

    def solo(i: int) -> None:
        state["cur"] = i
        for j, st in enumerate(structs):
            st.set_enabled(j == i)

    def apply_edges() -> None:
        for s, st in zip(meta, structs):
            if s["kind"] == "mesh":
                st.set_edge_width(1.0 if state["edges"] else 0.0)

    solo(state["cur"])

    if shots:
        # Non-interactive: save one screenshot per stage.
        shot_dir = Path(out_dir) / "screenshots"
        shot_dir.mkdir(exist_ok=True)
        ps.set_window_size(1400, 1000)
        for i, s in enumerate(meta):
            solo(i)
            for view, cam in (("iso", (1.0, -1.2, 1.0)), ("top", (0.0, -0.01, 1.0))):
                v = structs[i]
                ps.look_at_dir(_eye(v, cam), _center(v), (0, 0, 1) if view == "iso" else (0, 1, 0))
                ps.screenshot(str(shot_dir / f"{s['file'][:-4]}_{view}.png"), transparent_bg=False)
        return

    def callback() -> None:
        psim.PushItemWidth(200)
        if psim.Button("< Prev") or psim.IsKeyPressed(psim.ImGuiKey_LeftArrow):
            solo(max(0, state["cur"] - 1))
        psim.SameLine()
        if psim.Button("Next >") or psim.IsKeyPressed(psim.ImGuiKey_RightArrow):
            solo(min(len(meta) - 1, state["cur"] + 1))
        psim.SameLine()
        psim.TextUnformatted(f"{state['cur']:02d} / {len(meta) - 1:02d}")
        psim.TextWrapped(meta[state["cur"]]["desc"])
        changed, r = psim.SliderFloat("point radius", state["radius"], 0.0002, 0.006)
        if changed:
            state["radius"] = r
            for s, st in zip(meta, structs):
                if s["kind"] == "points":
                    st.set_radius(r, relative=True)
        changed, e = psim.Checkbox("mesh edges", state["edges"])
        if changed:
            state["edges"] = e
            apply_edges()
        psim.Separator()
        for i, (s, st) in enumerate(zip(meta, structs)):
            changed, en = psim.Checkbox(f"##en{i}", st.is_enabled())
            if changed:
                st.set_enabled(en)
            psim.SameLine()
            if psim.SmallButton(f"solo##{i}"):
                solo(i)
            psim.SameLine()
            psim.TextUnformatted(f"{s['file'][:2]} {s['desc']}")
        psim.PopItemWidth()

    ps.set_user_callback(callback)
    ps.show()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "out/classroom", shots="--screenshots" in sys.argv)
