"""Structure-preserving planar simplification for indoor 3DGS scenes.

Implementation of Khanal et al., "Structure-preserving Planar Simplification for
Indoor Environments" (arXiv:2408.06814), adapted to 3D Gaussian Splatting input.

Pipeline
  1. 3DGS ply -> point cloud (gaussian centers, opacity/scale filtered)
  2. Planar primitive extraction (RANSAC + normal check + connectivity)
  3. Alignment along Z axis (Algorithm 1) and Manhattan rotation about Z
  4. Segmentation into structured (ceiling/floor/walls) and non-structured (Eq. 1-3)
  5. Planar mesh estimation (axis-aligned or oriented rectangles)
  6. Vertex translation for walls (Algorithm 2, Eq. 4-9)
  7. Mesh clipping for ceiling/floor (Algorithm 3)
  8. Surface reconstruction of non-structured points
  9. Integration and export

Extensions that are not in the paper are marked with "Extension:" in comments.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import open3d as o3d
import shapely
from plyfile import PlyData
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

SH_C0 = 0.28209479177387814
DEBUG = bool(os.environ.get("PS_DEBUG"))
GAUSS: dict = {}  # filtered input gaussians (raw frame), filled by load_gaussians
K_HAT = np.array([0.0, 0.0, 1.0])


@dataclass(eq=False)
class Primitive:
    idx: np.ndarray  # indices into the point array
    normal: np.ndarray
    d: float  # plane: normal . p + d = 0
    label: str = "non_structured"
    color: np.ndarray = field(default_factory=lambda: np.full(3, 0.7))

    @property
    def n_points(self) -> int:
        return len(self.idx)


@dataclass
class PlanarMesh:
    vertices: np.ndarray  # (k, 3)
    triangles: np.ndarray  # (m, 3)
    color: np.ndarray
    label: str


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# 1. Input

def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """3DGS quaternions (w, x, y, z) -> rotation matrices (n, 3, 3)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1),
    ], 1)


def sample_gaussians(xyz, scales, quats, rgb, spacing: float, max_per: int, budget: int, seed=0):
    """Extension: sample points inside each gaussian, proportional to its footprint area.
    Textureless walls/ceilings are covered by few large flat gaussians, so centers alone
    under-represent them."""
    s_sorted = np.sort(scales, 1)
    area = s_sorted[:, 2] * s_sorted[:, 1]  # two largest axes
    k = np.clip(np.ceil(area / spacing ** 2), 1, max_per).astype(int)
    if k.sum() > budget:
        k = np.clip(np.floor(k * budget / k.sum()), 1, max_per).astype(int)
    rng = np.random.default_rng(seed)
    rep = np.repeat(np.arange(len(xyz)), k)
    eps = np.clip(rng.standard_normal((len(rep), 3)), -1.5, 1.5)
    eps[k[rep] == 1] = 0  # small gaussians: keep the center
    Rm = quat_to_rot(quats)
    local = eps * scales[rep]
    pts = xyz[rep] + np.einsum("nij,nj->ni", Rm[rep], local)
    normal, flat = gaussian_normals(scales, Rm)
    log(f"gaussian sampling: {len(xyz)} gaussians -> {len(pts)} points")
    return pts, rgb[rep], normal[rep], flat[rep]


def gaussian_normals(scales: np.ndarray, Rm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extension: a surface gaussian is a flat ellipsoid whose shortest axis is the surface
    normal (as used by SuGaR / 2DGS / PGSR). flatness = s_min / s_mid (small = flat)."""
    order = np.argsort(scales, 1)
    i_min, i_mid = order[:, 0], order[:, 1]
    ar = np.arange(len(scales))
    normal = Rm[ar, :, i_min]
    flat = scales[ar, i_min] / np.maximum(scales[ar, i_mid], 1e-12)
    return normal, flat


def load_gaussians(path: Path, min_opacity: float, max_scale_pct: float, sample: bool,
                   voxel_div: float, max_per: int, budget: int):
    v = PlyData.read(str(path))["vertex"].data
    names = v.dtype.names
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    keep = np.isfinite(xyz).all(1)
    if "opacity" in names:
        op = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
        keep &= op >= min_opacity
    scales = None
    if "scale_0" in names:
        scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float64))
        s = scales.max(1)
        keep &= s <= np.percentile(s, max_scale_pct)
    if "f_dc_0" in names:
        rgb = 0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1).astype(np.float64)
        rgb = np.clip(rgb, 0, 1)
    else:
        rgb = np.full((len(v), 3), 0.7)
    # Remove far floaters: keep the robust core of the scene.
    lo = np.percentile(xyz[keep], 1, 0)
    hi = np.percentile(xyz[keep], 99, 0)
    margin = 0.05 * (hi - lo)
    keep &= ((xyz >= lo - margin) & (xyz <= hi + margin)).all(1)
    log(f"gaussians: {len(v)} -> kept {keep.sum()} (opacity>={min_opacity})")
    GAUSS.clear()
    if scales is not None and "rot_0" in names and "opacity" in names:
        # Kept for the density-field reconstruction of NON-STRUCTURED parts.
        GAUSS.update(xyz=xyz[keep], scales=scales[keep], opacity=op[keep],
                     rot=quat_to_rot(np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)
                                     .astype(np.float64)[keep]))
    if sample and scales is not None and "rot_0" in names:
        quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float64)[keep]
        spacing = float(np.linalg.norm(np.percentile(xyz[keep], 98, 0) - np.percentile(xyz[keep], 2, 0))) / voxel_div
        return sample_gaussians(xyz[keep], scales[keep], quats, rgb[keep], spacing, max_per, budget)
    if scales is not None and "rot_0" in names:
        quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float64)[keep]
        normal, flat = gaussian_normals(scales[keep], quat_to_rot(quats))
        return xyz[keep], rgb[keep], normal, flat
    return xyz[keep], rgb[keep], None, None


def make_cloud(xyz: np.ndarray, rgb: np.ndarray, voxel: float, gnormal=None, gflat=None):
    """Voxel downsample + outlier removal. Normals come from the gaussians when given
    (nearest source sample), otherwise they are estimated from the neighbourhood."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    pcd = pcd.voxel_down_sample(voxel)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
    flat = None
    if gnormal is not None:
        _, nn = cKDTree(xyz).query(np.asarray(pcd.points))
        pcd.normals = o3d.utility.Vector3dVector(gnormal[nn])
        flat = gflat[nn]
    else:
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
    return pcd, flat


# 2. Planar primitive extraction

def fit_plane(pts: np.ndarray) -> tuple[np.ndarray, float]:
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[2] / np.linalg.norm(vt[2])
    return n, float(-n @ c)


def extract_primitives(pcd, dist: float, eps: float, min_points: int, max_planes: int,
                       normal_deg: float, max_misses: int = 30, flat=None, flat_max: float = 0.0) -> list[Primitive]:
    """Iterative RANSAC. Like efficient RANSAC [Schnabel 2007], inliers must agree with
    the plane normal and form a connected component."""
    o3d.utility.random.seed(0)
    pts = np.asarray(pcd.points)
    nrm = np.asarray(pcd.normals)
    remaining = np.arange(len(pts))
    if flat is not None and flat_max > 0:
        # Extension: points from non-flat gaussians (e.g. vegetation) never support a plane;
        # leaving them in makes RANSAC chase planes through trees and discard facade points.
        remaining = remaining[flat <= flat_max]
        log(f"flatness filter: {len(remaining)}/{len(pts)} points kept for RANSAC (s_min/s_mid <= {flat_max})")
    prims: list[Primitive] = []
    cos_t = np.cos(np.deg2rad(normal_deg))
    misses = 0
    reason = "max_planes"
    iters = 0
    while len(prims) < max_planes:
        if len(remaining) <= min_points:
            reason = "no points left"
            break
        if misses >= max_misses:
            reason = f"{max_misses} misses in a row"
            break
        iters += 1
        sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[remaining]))
        plane, inl = sub.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=2000)
        inl = np.asarray(inl)
        if len(inl) < min_points:
            reason = f"best plane has only {len(inl)} inliers (< {min_points})"
            break
        n = np.asarray(plane[:3]) / np.linalg.norm(plane[:3])
        cand = remaining[inl[np.abs(nrm[remaining[inl]] @ n) >= cos_t]]
        taken = []
        labels = np.zeros(0, int)
        if len(cand) >= min_points:
            cpcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[cand]))
            labels = np.asarray(cpcd.cluster_dbscan(eps=eps, min_points=8))
        if DEBUG:
            sizes = np.bincount(labels[labels >= 0]) if (labels >= 0).any() else np.zeros(1, int)
            log(f"    round {iters}: inliers={len(inl)} normal-ok={len(cand)} "
                f"largest_cluster={sizes.max()} n=({n[0]:.2f},{n[1]:.2f},{n[2]:.2f})")
        if len(cand) >= min_points:
            for lab in np.unique(labels[labels >= 0]):
                idx = cand[labels == lab]
                if len(idx) >= min_points:
                    pn, pd = fit_plane(pts[idx])
                    prims.append(Primitive(idx=idx, normal=pn, d=pd))
                    taken.append(idx)
        if taken:
            misses = 0
            remaining = np.setdiff1d(remaining, np.concatenate(taken), assume_unique=True)
        else:
            misses += 1
            # Drop these inliers from the search; they stay non-structured.
            remaining = np.setdiff1d(remaining, remaining[inl], assume_unique=True)
    log(f"primitives: {len(prims)} (points in primitives: {sum(p.n_points for p in prims)}/{len(pts)}), "
        f"{iters} RANSAC rounds, stopped: {reason}, {len(remaining)} points left")
    return prims


# 3. Alignment

def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def manhattan_frame(prims: list[Primitive]) -> np.ndarray:
    """Three dominant orthogonal directions from primitive normals (weighted by points)."""
    w = np.array([p.n_points for p in prims], float)
    N = np.array([p.normal for p in prims])
    M = (N * w[:, None]).T @ N
    d1 = np.linalg.eigh(M)[1][:, -1]
    perp = N - (N @ d1)[:, None] * d1
    pn = np.linalg.norm(perp, axis=1)
    sel = pn > 0.9
    perp = perp[sel] / pn[sel, None]
    M2 = (perp * w[sel, None]).T @ perp
    d2 = np.linalg.eigh(M2)[1][:, -1]
    d2 -= (d2 @ d1) * d1
    d2 /= np.linalg.norm(d2)
    return np.stack([d1, d2, np.cross(d1, d2)])


def align(pts: np.ndarray, prims: list[Primitive], up_hint: str) -> np.ndarray:
    """Return rotation R (aligned = R @ p)."""
    # Coarse up axis. Extension: 3DGS frames are arbitrary (COLMAP is often y-down),
    # while Algorithm 1 assumes a roughly z-up input.
    axes = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
    if up_hint == "auto":
        # The largest plane of an indoor capture is the floor (or ceiling), the same premise as
        # Algorithm 1. Take the Manhattan axis closest to its normal.
        frame = manhattan_frame(prims)
        biggest = max(prims, key=lambda p: p.n_points)
        up = frame[int(np.argmax(np.abs(frame @ biggest.normal)))]
    else:
        up = np.array(axes[up_hint[-1]], float) * (-1 if up_hint.startswith("-") else 1)
    R0 = rotation_between(up, K_HAT)

    # Algorithm 1: alignment along Z using near-horizontal primitives (|c| >= 0.6).
    U, D = [], []
    for p in prims:
        n = R0 @ p.normal
        if abs(n[2]) >= 0.6:
            (U if n[2] > 0 else D).append(p)
    cand = U if len(U) > len(D) else D
    if cand:
        ref = max(cand, key=lambda p: p.n_points)
        n = R0 @ ref.normal
        n = n if n[2] > 0 else -n
        # Extension: the paper aligns to the single largest plane. A noisy 3DGS fit can be tilted
        # by a few degrees, so average all primitives within 10 deg of it (weighted by points).
        M = np.zeros((3, 3))
        for p in prims:
            m = R0 @ p.normal
            if abs(m @ n) > np.cos(np.deg2rad(10)):
                M += p.n_points * np.outer(m, m)
        n_avg = np.linalg.eigh(M)[1][:, -1]
        n_avg = n_avg if n_avg[2] > 0 else -n_avg
        R1 = rotation_between(n_avg, K_HAT) @ R0
    else:
        R1 = R0

    # XY-plane alignment: rotate about Z so walls follow X/Y (Manhattan, angle mod 90).
    acc = 0j
    for p in prims:
        n = R1 @ p.normal
        if abs(n[2]) < 0.2:
            acc += p.n_points * np.exp(4j * np.arctan2(n[1], n[0]))
    phi = np.angle(acc) / 4 if abs(acc) > 0 else 0.0
    c, s = np.cos(-phi), np.sin(-phi)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    R = Rz @ R1

    # Up sign. Extension: furniture mass is near the floor, so more non-horizontal
    # points in the lower third means +Z is up.
    z = pts @ R[2]
    horiz = np.zeros(len(pts), bool)
    for p in prims:
        if abs((R @ p.normal)[2]) > np.cos(np.deg2rad(20)):
            horiz[p.idx] = True
    z0, z1 = np.percentile(z, [2, 98])
    lower = np.sum(~horiz & (z < z0 + (z1 - z0) / 3))
    upper = np.sum(~horiz & (z > z1 - (z1 - z0) / 3))
    if up_hint == "auto" and upper > lower:
        R = np.diag([1.0, -1.0, -1.0]) @ R
    return R


# 4. Segmentation

def angle_to_k(n: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1))))


def horizontal_score(p: Primitive, pts: np.ndarray, npts_max: float, area_max: float) -> float:
    q = pts[p.idx]
    lo, hi = np.percentile(q, [1, 99], 0)
    area = (hi[0] - lo[0]) * (hi[1] - lo[1])
    # Paper: "combination of number of points and volume of the bounding box".
    return p.n_points / npts_max + area / max(area_max, 1e-9)


def plane_area(p: Primitive, pts: np.ndarray) -> float:
    lo, hi = np.percentile(pts[p.idx], [1, 99], 0)
    return float((hi[0] - lo[0]) * (hi[1] - lo[1]))


def find_floor_ceiling(prims, pts):
    horiz = [p for p in prims if angle_to_k(p.normal) < 20]
    if not horiz:
        return None, None, horiz
    npts_max = max(p.n_points for p in horiz)
    area_max = max(plane_area(p, pts) for p in horiz)
    zmid = float(np.mean(np.percentile(pts[:, 2], [2, 98])))
    hz = {id(p): float(pts[p.idx, 2].mean()) for p in horiz}
    # The 10% point rule (paper, multi-story) is also applied here so that a small fragment
    # is not taken as the ceiling when the ceiling was not captured.
    up = [p for p in horiz if hz[id(p)] > zmid and p.n_points >= 0.1 * npts_max]
    dn = [p for p in horiz if hz[id(p)] <= zmid]
    ceil = max(up, key=lambda p: horizontal_score(p, pts, npts_max, area_max)) if up else None
    floor = max(dn, key=lambda p: horizontal_score(p, pts, npts_max, area_max)) if dn else None
    return floor, ceil, horiz


def find_ground(prims, pts):
    """Outdoor: the ground is the highest-scoring horizontal plane in the lower half."""
    floor, _, horiz = find_floor_ceiling(prims, pts)
    return floor, horiz


def segment_outdoor(prims, pts, facade_min_height: float, roof_min_height: float, slanted_deg: float,
                    ground_tol: float):
    """Outdoor variant (Extension). Roles: floor -> ground, wall -> facade, ceiling -> roof.
    Follows the building model of City3D / Lafarge & Mallet: planar roofs connected to the
    ground by vertical walls; vegetation and other irregular parts stay non-structured."""
    ground, horiz = find_ground(prims, pts)
    if not horiz:
        return
    npts_max = max(p.n_points for p in horiz)
    for p in prims:
        theta = angle_to_k(p.normal)
        z = pts[p.idx, 2]
        h = float(z.mean())
        if theta < 20:
            if p is ground or (abs(h) <= ground_tol and p.n_points >= 0.1 * npts_max):
                p.label = "floor"  # ground
            elif h >= roof_min_height:
                p.label = "ceiling"  # roof
        elif theta > 85:
            if np.subtract(*np.percentile(z, [99, 1])) > facade_min_height:
                p.label = "wall"  # facade
        elif slanted_deg <= theta <= 90 - slanted_deg and h >= roof_min_height:
            p.label = "slanted_ceiling"  # pitched roof


def segment(prims, pts, wall_min_height: float, slanted_deg: float):
    """Eq. (1)-(3). Heights are measured from the floor (z=0 after normalisation)."""
    floor, ceil, horiz = find_floor_ceiling(prims, pts)
    if not horiz:
        return
    npts_max = max(p.n_points for p in horiz)
    h_ceil = float(pts[ceil.idx, 2].mean()) if ceil else float(np.percentile(pts[:, 2], 98))
    for p in prims:
        theta = angle_to_k(p.normal)
        z = pts[p.idx, 2]
        h = float(z.mean())
        big = p.n_points >= 0.1 * npts_max  # multi-story rule: >=10% of largest horizontal plane
        if theta < 20:
            if p is ceil or (h >= 0.7 * h_ceil and big):
                p.label = "ceiling"
            elif p is floor or ((h_ceil - h) >= 0.9 * h_ceil and big):
                p.label = "floor"
        elif theta > 85:
            if np.subtract(*np.percentile(z, [99, 1])) > wall_min_height:
                p.label = "wall"
        elif theta >= slanted_deg and theta <= 90 - slanted_deg and h >= 0.7 * h_ceil and big:
            p.label = "slanted_ceiling"


def _plane_for_merge(p: Primitive, pts: np.ndarray, horizontal: bool) -> tuple[np.ndarray, float]:
    if not horizontal:
        return p.normal, p.d
    n = np.array([p.normal[0], p.normal[1], 0.0])
    n /= np.linalg.norm(n)
    return n, float(-np.mean(pts[p.idx] @ n))


def merge_coplanar(prims, pts, ang_deg=5.0, offset=0.08, gap=0.3, label=None, horizontal=False):
    """Extension: merge coplanar fragments of one plane (the paper lists these as a RANSAC
    limitation; sparse 3DGS ceilings are split into many fragments). With horizontal=True
    (walls) only the horizontal part of the normal is compared, since walls are made vertical."""
    walls = [p for p in prims if label is None or p.label == label]
    cos_t = np.cos(np.deg2rad(ang_deg))
    trees = {id(p): cKDTree(pts[p.idx]) for p in walls}
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(walls):
            na, da = _plane_for_merge(a, pts, horizontal)
            for b in walls[i + 1:]:
                nb, dbb = _plane_for_merge(b, pts, horizontal)
                if abs(na @ nb) < cos_t:
                    continue
                db = dbb if na @ nb > 0 else -dbb
                if abs(da - db) > offset:
                    continue
                dd, _ = trees[id(a)].query(pts[b.idx][:: max(1, b.n_points // 500)], distance_upper_bound=gap)
                if not np.isfinite(dd).any():
                    continue
                a.idx = np.concatenate([a.idx, b.idx])
                a.normal, a.d = fit_plane(pts[a.idx])
                trees[id(a)] = cKDTree(pts[a.idx])
                b.label = "merged"
                walls.remove(b)
                merged = True
                break
            if merged:
                break
    prims[:] = [p for p in prims if p.label != "merged"]


# 5. Planar mesh estimation

def snap_axis(n: np.ndarray, tol_deg: float) -> tuple[np.ndarray, bool]:
    """Axis-aligned if the normal is within tol of a coordinate axis."""
    i = int(np.argmax(np.abs(n)))
    if abs(n[i]) >= np.cos(np.deg2rad(tol_deg)):
        e = np.zeros(3)
        e[i] = np.sign(n[i])
        return e, True
    return n, False


def rect_mesh(corners: np.ndarray, color, label) -> PlanarMesh:
    return PlanarMesh(corners, np.array([[0, 1, 2], [0, 2, 3]]), color, label)


@dataclass
class Wall:
    prim: Primitive
    n: np.ndarray
    d: float
    u: np.ndarray
    s: list  # [s_lo, s_hi] along u
    t: list  # [z_lo, z_hi]

    def corners(self) -> np.ndarray:
        base = -self.d * self.n
        return np.array([base + s * self.u + z * K_HAT for s, z in
                         [(self.s[0], self.t[0]), (self.s[1], self.t[0]), (self.s[1], self.t[1]), (self.s[0], self.t[1])]])


def build_walls(prims, pts, tol_deg) -> list[Wall]:
    walls = []
    for p in prims:
        if p.label != "wall":
            continue
        q = pts[p.idx]
        # Slanted walls are reoriented to be vertical (paper, Sec. 5.2).
        n = p.normal.copy()
        n[2] = 0
        n /= np.linalg.norm(n)
        n, _ = snap_axis(n, tol_deg)
        d = float(-np.mean(q @ n))
        u = np.cross(K_HAT, n)
        s = q @ u
        walls.append(Wall(p, n, d, u, list(np.percentile(s, [1, 99])), list(np.percentile(q[:, 2], [1, 99]))))
    return walls


# Adjacency graph G

def adjacency(prims_a, prims_b, pts, dist) -> dict[int, list[int]]:
    trees = [cKDTree(pts[p.idx]) for p in prims_b]
    G = {}
    for i, a in enumerate(prims_a):
        qa = pts[a.idx][:: max(1, a.n_points // 3000)]
        G[i] = []
        for j, (b, tb) in enumerate(zip(prims_b, trees)):
            if a is b:
                continue
            dd, _ = tb.query(qa, distance_upper_bound=dist)
            if np.isfinite(dd).any():
                G[i].append(j)
    return G


# 6. Vertex translation (Algorithm 2)

def vertex_translation(walls: list[Wall], G, th_parallel=0.001, th_sep=0.5, min_cross=np.sin(np.deg2rad(30))):
    moves = 0
    for i, wi in enumerate(walls):
        best: dict[int, tuple[float, float] | None] = {0: None, 1: None}  # edge -> (|VQ|, new s)
        for j in G[i]:
            wj = walls[j]
            cross = np.cross(wi.n, wj.n)
            # th_parallel as in the paper; min_cross is an extension for near-parallel noisy planes.
            if (np.abs(cross) < th_parallel).all() or np.linalg.norm(cross) < min_cross:
                continue
            A = np.array([[0, 0, 1], wi.n, wj.n])  # Eq. (4)
            B = np.array([0, -wi.d, -wj.d])
            X = np.linalg.solve(A, B)  # Eq. (5)
            n3 = cross / np.linalg.norm(cross)  # Eq. (6)
            c = wi.corners()
            edges = {0: c[0], 1: c[1]}  # bottom vertex of the left/right vertical edge
            dists = {}
            for e, V in edges.items():
                VX = X - V
                QX = (VX @ n3) * n3  # Eq. (8), projection of VX on n3
                dists[e] = VX - QX  # Eq. (7)
            e = min(dists, key=lambda k: np.linalg.norm(dists[k]))  # vertex nearest to the line
            VQ = dists[e]
            if np.linalg.norm(VQ) > th_sep:
                continue
            Q = edges[e] + VQ  # Eq. (9)
            cand = (float(np.linalg.norm(VQ)), float(Q @ wi.u))
            prev = best[e]
            if prev is None or cand[0] < prev[0]:
                best[e] = cand
        for e, b in best.items():
            if b is not None:
                wi.s[e] = b[1]
                moves += 1
    log(f"vertex translation: moved {moves} wall edges")


# 7. Mesh clipping (Algorithm 3)

def halfplanes(n2: np.ndarray, d: float, bounds) -> tuple[Polygon, Polygon]:
    """Split the plane along n2 . p + d = 0 into positive / negative half-plane boxes."""
    x0, y0, x1, y1 = bounds
    L = 10 * (abs(x1 - x0) + abs(y1 - y0) + 1)
    p0 = -d * n2
    t = np.array([-n2[1], n2[0]])
    a, b = p0 - L * t, p0 + L * t
    pos = Polygon([a, b, b + L * n2, a + L * n2])
    neg = Polygon([a, b, b - L * n2, a - L * n2])
    return pos, neg


def clip_horizontal(prim: Primitive, pts: np.ndarray, walls: list[Wall], wall_ids: list[int], th_clip: int,
                    expand: float = 0.0, density_ratio: float = 0.0):
    q = pts[prim.idx]
    lo, hi = np.percentile(q[:, :2], [0.5, 99.5], 0)
    # Extension: th_clip is an absolute point count in the paper. Sampled 3DGS clouds are dense,
    # so a piece must also reach density_ratio x the plane's mean density.
    ref_density = len(q) / max(float(np.prod(hi - lo)), 1e-9)
    # Extension: grow the start rectangle so that the walls, not the (occluded) extent of the
    # floor/ceiling points, define the boundary. Parts beyond a wall fail th_clip and are dropped.
    lo, hi = lo - expand, hi + expand
    pieces = [shapely.box(lo[0], lo[1], hi[0], hi[1])]
    x, y = q[:, 0], q[:, 1]
    for wid in wall_ids:
        w = walls[wid]
        n2 = w.n[:2] / np.linalg.norm(w.n[:2])
        d2 = float(w.d / np.linalg.norm(w.n[:2]))
        new = []
        for poly in pieces:
            pos, neg = halfplanes(n2, d2, poly.bounds)
            for part in (poly.intersection(pos), poly.intersection(neg)):
                if part.is_empty or part.area <= 1e-9 or part.geom_type != "Polygon":
                    continue
                bx0, by0, bx1, by1 = part.bounds
                crop = (x >= bx0) & (x <= bx1) & (y >= by0) & (y <= by1)  # cropped pcd (AABB)
                cnt = int(shapely.contains_xy(part, x[crop], y[crop]).sum())
                if cnt > th_clip and cnt / part.area >= density_ratio * ref_density:
                    new.append(part)
        pieces = new
    return pieces


def polygon_to_mesh(poly: Polygon, z: float, color, label) -> PlanarMesh:
    xy = shapely.get_coordinates(shapely.get_exterior_ring(poly))[:-1]
    v = np.column_stack([xy, np.full(len(xy), z)])
    tris = np.array([[0, k, k + 1] for k in range(1, len(xy) - 1)])  # convex pieces -> fan
    return PlanarMesh(v, tris, color, label)


def oriented_plane_mesh(p: Primitive, pts, color, label) -> PlanarMesh:
    """Oriented mesh for primitives not orthogonal to the axes (minimum rotated rectangle)."""
    q = pts[p.idx]
    n = p.normal
    u = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c = q.mean(0)
    uv = np.column_stack([(q - c) @ u, (q - c) @ v])
    lo, hi = np.percentile(uv, [1, 99], 0)
    uv = uv[((uv >= lo) & (uv <= hi)).all(1)]
    rect = shapely.minimum_rotated_rectangle(shapely.MultiPoint(uv))
    xy = shapely.get_coordinates(rect)[:4]
    proj = c + (n @ c + p.d) * -n  # project centroid onto plane
    corners = np.array([proj + a * u + b * v for a, b in xy])
    return rect_mesh(corners, color, label)


# 8. Non-structured surface reconstruction

def cube_rotations() -> list[np.ndarray]:
    """World->camera rotations (Open3D camera: x right, y down, z forward) for 6 cube faces."""
    out = []
    for fwd, up in [((1, 0, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)),
                    ((0, -1, 0), (0, 0, 1)), ((0, 0, 1), (0, 1, 0)), ((0, 0, -1), (0, 1, 0))]:
        z = np.array(fwd, float)
        y = -np.array(up, float)
        x = np.cross(y, z)
        out.append(np.stack([x, y, z]))
    return out


def virtual_cameras(pts, lo, hi, spacing: float, heights: list[float], clearance: float) -> np.ndarray:
    """Grid of camera positions inside the scene box that are not inside/too close to geometry."""
    xs = np.arange(lo[0] + spacing / 2, hi[0], spacing)
    ys = np.arange(lo[1] + spacing / 2, hi[1], spacing)
    cand = np.array([(x, y, z) for x in xs for y in ys for z in heights])
    if len(cand) == 0:
        return cand
    d, _ = cKDTree(pts).query(cand)
    return cand[d > clearance]


def render_depth(pts, rgb, is_occluder, C, Rw, res: int, splat: float, max_depth: float):
    """Point splatting z-buffer for one cube face (90 deg FOV). Pixels won by occluder points
    (STRUCTURED surfaces) get depth 0 so they block the view but are not integrated."""
    f = res / 2.0
    pc = (pts - C) @ Rw.T
    z = pc[:, 2]
    ok = (z > 0.05) & (z < max_depth)
    pc, z, col, occ = pc[ok], z[ok], rgb[ok], is_occluder[ok]
    u = f * pc[:, 0] / z + f - 0.5
    v = f * pc[:, 1] / z + f - 0.5
    r = np.clip(np.ceil(f * splat / z), 1, 6).astype(int)
    order = np.argsort(-z)  # far first, so near points overwrite
    u, v, z, col, occ, r = u[order], v[order], z[order], col[order], occ[order], r[order]
    depth = np.full(res * res, np.inf)
    owner = np.full(res * res, -1)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    rmax = int(r.max()) if len(r) else 0
    # Splat discs largest offsets first so a point's centre pixel wins over its own rim.
    offs = sorted(((dx, dy) for dx in range(-rmax, rmax + 1) for dy in range(-rmax, rmax + 1)),
                  key=lambda o: -(o[0] ** 2 + o[1] ** 2))
    for dx, dy in offs:
        m = r * r >= dx * dx + dy * dy
        uu, vv = ui[m] + dx, vi[m] + dy
        inb = (uu >= 0) & (uu < res) & (vv >= 0) & (vv < res)
        idx = np.flatnonzero(m)[inb]
        pix = vv[inb] * res + uu[inb]
        # Only overwrite if nearer (far-to-near order inside one offset pass).
        nearer = z[idx] < depth[pix]
        depth[pix[nearer]] = z[idx[nearer]]
        owner[pix[nearer]] = idx[nearer]
    depth = depth.reshape(res, res)
    owner = owner.reshape(res, res)
    # Visibility test: remove see-through pixels much farther than their neighbourhood.
    from scipy.ndimage import minimum_filter
    dmin = minimum_filter(np.where(np.isfinite(depth), depth, 1e9), size=7)
    valid = np.isfinite(depth) & (depth <= dmin * 1.05 + 2 * splat)
    has = owner >= 0
    valid &= has
    valid[has] &= ~occ[owner[has]]
    color = np.zeros((res, res, 3), np.uint8)
    color[has] = (np.clip(col[owner[has]], 0, 1) * 255).astype(np.uint8)
    depth = np.where(valid, depth, 0.0).astype(np.float32)
    return depth, color


def tsdf_surface(pts, rgb, occ_pts, lo, hi, voxel, tsdf_voxel, trunc_vox, res, cam_spacing,
                 cam_heights, max_depth, weight_min=1.0):
    """Extension: TSDF fusion [Curless & Levoy 1996] of depth maps rendered from virtual
    cube-map cameras (the 3DGS file has no camera poses)."""
    all_pts = np.vstack([pts, occ_pts]) if len(occ_pts) else pts
    all_rgb = np.vstack([rgb, np.zeros((len(occ_pts), 3))]) if len(occ_pts) else rgb
    is_occ = np.r_[np.zeros(len(pts), bool), np.ones(len(occ_pts), bool)]
    cams = virtual_cameras(all_pts, lo, hi, cam_spacing, cam_heights, clearance=3 * voxel)
    log(f"TSDF: {len(cams)} virtual camera positions x 6 faces, res={res}, voxel={tsdf_voxel:.3f} m")
    # Tensor VoxelBlockGrid (the legacy ScalableTSDFVolume returns empty meshes in the
    # Open3D 0.20 Windows wheel).
    o3c = o3d.core
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)), voxel_size=tsdf_voxel, block_resolution=8, block_count=200_000)
    K = o3c.Tensor(np.array([[res / 2, 0, res / 2 - 0.5], [0, res / 2, res / 2 - 0.5], [0, 0, 1]]))
    trunc = trunc_vox * tsdf_voxel
    n_valid = 0
    for C in cams:
        for Rw in cube_rotations():
            depth, color = render_depth(all_pts, all_rgb, is_occ, C, Rw, res, splat=1.0 * voxel,
                                        max_depth=max_depth)
            if (depth > 0).sum() < 50:
                continue
            n_valid += 1
            ext = np.eye(4)
            ext[:3, :3] = Rw
            ext[:3, 3] = -Rw @ C
            E = o3c.Tensor(ext)
            dt = o3d.t.geometry.Image(o3c.Tensor(depth))
            ct = o3d.t.geometry.Image(o3c.Tensor(color.astype(np.float32) / 255.0))
            blk = vbg.compute_unique_block_coordinates(dt, K, E, 1.0, max_depth, trunc_voxel_multiplier=trunc_vox)
            vbg.integrate(blk, dt, ct, K, E, 1.0, max_depth, trunc_voxel_multiplier=trunc_vox)
    log(f"TSDF: integrated {n_valid} depth maps (trunc={trunc:.3f} m)")
    if n_valid == 0:
        return o3d.geometry.TriangleMesh(), cams
    mesh = vbg.extract_triangle_mesh(weight_threshold=weight_min).to_legacy()
    return mesh, cams


def density_surface(mu, rot, scales, alpha, lo, hi, vd, level, sigma_cut=3.0, max_half=10):
    """Extension (no training): evaluate the gaussian density field
    sum_i alpha_i exp(-1/2 (x-mu_i)^T Sigma_i^-1 (x-mu_i)) on a voxel grid and extract the
    iso-surface with Marching Cubes. Same field as the SuGaR / GOF level-set extraction,
    but on the unmodified 3DGS."""
    from skimage.measure import marching_cubes
    lo = lo - 2 * vd
    hi = hi + 2 * vd
    shape = np.ceil((hi - lo) / vd).astype(int) + 1
    log(f"density: {len(mu)} gaussians, grid {shape.tolist()} ({np.prod(shape) / 1e6:.1f} M voxels, {vd:.3f} m)")
    # Anti-aliasing: a gaussian thinner than the voxel would fall between samples.
    s = np.maximum(scales, 0.5 * vd)
    inv_cov = np.einsum("nij,nj,nkj->nik", rot, 1.0 / s ** 2, rot)
    half = np.clip(np.ceil(sigma_cut * s.max(1) / vd).astype(int), 1, max_half)
    centre = np.round((mu - lo) / vd).astype(int)
    grid = np.zeros(int(np.prod(shape)), np.float32)
    for k in np.unique(half):
        g = np.flatnonzero(half == k)
        r = np.arange(-k, k + 1)
        offs = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        chunk = max(1, int(4_000_000 // len(offs)))
        for st in range(0, len(g), chunk):
            gi = g[st:st + chunk]
            idx = centre[gi, None, :] + offs[None]                  # (n, m, 3)
            d = (idx * vd + lo) - mu[gi, None, :]
            m = np.einsum("nmi,nij,nmj->nm", d, inv_cov[gi], d)
            val = (alpha[gi, None] * np.exp(-0.5 * m)).astype(np.float32)
            ok = (val > 1e-4) & (idx >= 0).all(-1) & (idx < shape).all(-1)
            flat = np.ravel_multi_index(tuple(idx[ok].T), shape)
            np.add.at(grid, flat, val[ok])
    grid = grid.reshape(shape)
    log(f"density: max={grid.max():.2f}, voxels above level {level}: {(grid > level).sum()}")
    if grid.max() <= level:
        return o3d.geometry.TriangleMesh()
    verts, faces, _, _ = marching_cubes(grid, level=level)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts * vd + lo),
                                     o3d.utility.Vector3iVector(faces[:, ::-1].astype(np.int32)))
    return mesh


def reconstruct_nonstructured(pts, rgb, room_lo, room_hi, voxel, depth, target_faces,
                              method="poisson", occ_pts=None, tsdf_opts=None, density_opts=None):
    keep = ((pts >= room_lo) & (pts <= room_hi)).all(1)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[keep]))
    pcd.colors = o3d.utility.Vector3dVector(rgb[keep])
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)  # statistical treatment
    cams = None
    if len(pcd.points) < 100:
        return None, pcd, None, cams
    if method == "tsdf":
        o = tsdf_opts or {}
        mesh, cams = tsdf_surface(np.asarray(pcd.points), np.asarray(pcd.colors),
                                  occ_pts if occ_pts is not None else np.zeros((0, 3)),
                                  room_lo, room_hi, voxel, **o)
        if len(mesh.triangles) == 0:
            return None, pcd, None, cams
    elif method == "density":
        mesh = density_surface(**density_opts)
        if len(mesh.triangles) == 0:
            return None, pcd, None, cams
    else:
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
        # Objects are seen from inside the room, so face normals toward the room centre.
        center = (room_lo + room_hi) / 2
        pcd.orient_normals_towards_camera_location(center)
        mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
        dens = np.asarray(dens)
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.05))
    # Trim surface far from the samples.
    tree = cKDTree(np.asarray(pcd.points))
    dd, nn = tree.query(np.asarray(mesh.vertices))
    mesh.remove_vertices_by_mask(dd > 2.5 * voxel)
    tri_c, n_c, _ = mesh.cluster_connected_triangles()
    tri_c, n_c = np.asarray(tri_c), np.asarray(n_c)
    mesh.remove_triangles_by_mask(n_c[tri_c] < 50)
    mesh.remove_unreferenced_vertices()
    dense = o3d.geometry.TriangleMesh(mesh)
    _, nn = tree.query(np.asarray(dense.vertices))
    dense.vertex_colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[nn])
    if len(mesh.triangles) > target_faces:
        mesh = mesh.simplify_quadric_decimation(target_faces)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    _, nn = tree.query(np.asarray(mesh.vertices))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[nn])
    mesh.compute_vertex_normals()
    return mesh, pcd, dense, cams


# 9. Integration / export

def to_o3d(meshes: list[PlanarMesh]) -> o3d.geometry.TriangleMesh:
    out = o3d.geometry.TriangleMesh()
    for m in meshes:
        t = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.triangles))
        t.vertex_colors = o3d.utility.Vector3dVector(np.tile(m.color, (len(m.vertices), 1)))
        out += t
    out.compute_vertex_normals()
    return out


def rmse_to_mesh(mesh: o3d.geometry.TriangleMesh, query: np.ndarray) -> float:
    if len(mesh.triangles) == 0 or len(query) == 0:
        return float("nan")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    d = scene.compute_distance(o3d.core.Tensor(query.astype(np.float32))).numpy()
    return float(np.sqrt(np.mean(d ** 2)))


LABEL_COLORS = {
    "ceiling": [0.35, 0.60, 0.95], "slanted_ceiling": [0.55, 0.45, 0.95], "floor": [0.55, 0.35, 0.20],
    "wall": [0.95, 0.55, 0.20], "non_structured": [0.60, 0.60, 0.60],
}


class Stages:
    """Save each processing stage to out/stages for the viewer (viewer.py)."""

    def __init__(self, root: Path):
        self.dir = root / "stages"
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in self.dir.glob("*.ply"):
            f.unlink()
        self.meta: list[dict] = []

    def _add(self, name: str, kind: str, desc: str) -> Path:
        path = self.dir / f"{len(self.meta):02d}_{name}.ply"
        self.meta.append({"file": path.name, "kind": kind, "name": name, "desc": desc})
        return path

    def points(self, name: str, pts: np.ndarray, colors: np.ndarray, desc: str) -> None:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, float).reshape(-1, 3) * np.ones((len(pts), 1)))
        o3d.io.write_point_cloud(str(self._add(name, "points", desc)), pcd)

    def mesh(self, name: str, mesh: o3d.geometry.TriangleMesh, desc: str) -> None:
        o3d.io.write_triangle_mesh(str(self._add(name, "mesh", desc)), mesh)

    def prims(self, name: str, pts: np.ndarray, groups: list[np.ndarray], desc: str) -> None:
        rng = np.random.default_rng(0)
        idx = np.concatenate(groups) if groups else np.zeros(0, int)
        col = np.concatenate([np.tile(rng.random(3) * 0.8 + 0.2, (len(g), 1)) for g in groups]) if groups else np.zeros((0, 3))
        self.points(name, pts[idx], col, desc)

    def finish(self) -> None:
        (self.dir / "stages.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")


def run(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    st = Stages(out)
    t0 = time.time()

    xyz, rgb, gnormal, gflat = load_gaussians(Path(args.input), args.min_opacity, args.max_scale_pct,
                                              not args.centers_only, args.voxel_div,
                                              args.max_samples_per_gaussian, args.sample_budget)
    use_gn = args.normals == "gaussian" or (args.normals == "auto" and args.scene == "outdoor")
    flat_max = args.flat_max if args.flat_max >= 0 else (0.3 if args.scene == "outdoor" else 0.0)
    lo, hi = np.percentile(xyz, [2, 98], 0)
    diag = float(np.linalg.norm(hi - lo))
    voxel_raw = diag / args.voxel_div
    pcd, flat = make_cloud(xyz, rgb, voxel_raw, gnormal if use_gn else None, gflat if use_gn else None)
    if flat is None and flat_max > 0 and gnormal is not None:
        _, nn = cKDTree(xyz).query(np.asarray(pcd.points))
        flat = gflat[nn]
    log(f"cloud: {len(pcd.points)} points, voxel(raw)={voxel_raw:.4f}")
    pts_raw = np.asarray(pcd.points)
    rgb_c = np.asarray(pcd.colors)

    prims = extract_primitives(pcd, dist=args.ransac_dist_vox * voxel_raw, eps=args.dbscan_eps_vox * voxel_raw,
                               min_points=args.min_prim_points, max_planes=args.max_planes,
                               normal_deg=args.normal_deg, max_misses=args.max_misses,
                               flat=flat, flat_max=flat_max)
    groups_ransac = [p.idx.copy() for p in prims]
    if not args.no_merge:
        merge_coplanar(prims, pts_raw, offset=3 * voxel_raw, gap=args.merge_gap_vox * voxel_raw)
        log(f"primitives after coplanar merge: {len(prims)}")
    groups_merged = [p.idx.copy() for p in prims]

    R = align(pts_raw, prims, args.up)
    pts = pts_raw @ R.T
    for p in prims:
        p.normal, p.d = fit_plane(pts[p.idx])

    # Metric scale. Extension: 3DGS has no metric scale, so map floor-ceiling to --room-height.
    floor, ceil, _ = find_floor_ceiling(prims, pts)
    z_floor = float(pts[floor.idx, 2].mean()) if floor else float(np.percentile(pts[:, 2], 2))
    if args.scene == "outdoor":
        # Extension: no ceiling outdoors. Use --units-per-meter if known, otherwise map the
        # 98th percentile height above the ground to --scene-height.
        if args.units_per_meter > 0:
            scale = 1.0 / args.units_per_meter
        else:
            scale = args.scene_height / (float(np.percentile(pts[:, 2], 98)) - z_floor)
        log(f"ground={'found' if floor else 'missing'} scale={scale:.4f}")
    else:
        z_ceil = float(pts[ceil.idx, 2].mean()) if ceil else float(np.percentile(pts[:, 2], 98))
        scale = args.room_height / (z_ceil - z_floor)
        log(f"floor={'found' if floor else 'missing'} ceiling={'found' if ceil else 'missing'} scale={scale:.4f}")
    shift = np.array([0, 0, -z_floor])
    pts = (pts + shift) * scale
    for p in prims:
        p.normal, p.d = fit_plane(pts[p.idx])
    voxel = voxel_raw * scale

    # Stages 0-3 (the raw-frame cloud is shown as-is; later stages are aligned, metric, z-up).
    raw_center = np.median(pts_raw, 0)
    st.points("input_gaussian_centers_raw_frame", (pts_raw - raw_center) * scale, rgb_c,
              "3DGS points (filtered + sampled, original frame, before alignment)")
    st.points("aligned_points", pts, rgb_c, "Aligned to Z axis (Algorithm 1) + metric scale")
    st.prims("primitives_ransac", pts, groups_ransac, f"RANSAC planar primitives ({len(groups_ransac)})")
    st.prims("primitives_merged", pts, groups_merged, f"Primitives after coplanar merge ({len(groups_merged)})")

    if args.scene == "outdoor":
        segment_outdoor(prims, pts, args.facade_min_height, args.roof_min_height, args.slanted_deg,
                        args.ground_tol)
    else:
        segment(prims, pts, args.wall_min_height, args.slanted_deg)
    if not args.no_merge:
        merge_coplanar(prims, pts, offset=0.1, gap=args.th_sep, label="wall", horizontal=True)
    for p in prims:
        p.color = rgb_c[p.idx].mean(0)
    counts = {k: sum(p.label == k for p in prims) for k in LABEL_COLORS}
    log(f"segmentation: {counts}")
    if args.verbose:
        zh = np.histogram(pts[:, 2], bins=14)
        log("z histogram: " + " ".join(f"{e:.2f}:{c}" for e, c in zip(zh[1], zh[0])))
        for i, p in enumerate(prims):
            q = pts[p.idx]
            ext = np.percentile(q, 99, 0) - np.percentile(q, 1, 0)
            log(f"  #{i:02d} {p.label:15s} theta={angle_to_k(p.normal):5.1f} h={q[:, 2].mean():5.2f} "
                f"n={p.n_points:6d} ext=({ext[0]:.2f},{ext[1]:.2f},{ext[2]:.2f})")

    # Segmentation (STRUCTURED / NON-STRUCTURED)
    labels = np.full(len(pts), "non_structured", dtype=object)
    for p in prims:
        if p.label != "non_structured":
            labels[p.idx] = p.label
    struct_mask = labels != "non_structured"
    seg_colors = np.array([LABEL_COLORS[l] for l in labels])
    st.points("segmentation", pts, seg_colors,
              "Segmentation: roof=blue / ground=brown / facade=orange / NON-STRUCTURED=gray" if args.scene == "outdoor"
              else "Segmentation: ceiling=blue / floor=brown / wall=orange / NON-STRUCTURED=gray")
    st.points("structured_points", pts[struct_mask], seg_colors[struct_mask], "STRUCTURED points")
    st.points("nonstructured_points", pts[~struct_mask], rgb_c[~struct_mask], "NON-STRUCTURED points")
    o3d.io.write_point_cloud(str(out / "segmentation.ply"), _colored(pts, seg_colors))

    # Planar mesh estimation
    walls = build_walls(prims, pts, args.axis_tol)
    wall_prims = [w.prim for w in walls]
    horiz = [p for p in prims if p.label in ("ceiling", "floor")]
    init = [rect_mesh(w.corners(), w.prim.color, "wall") for w in walls]
    for p in horiz:
        q = pts[p.idx]
        lo2, hi2 = np.percentile(q[:, :2], [0.5, 99.5], 0)
        z = float(q[:, 2].mean())
        init.append(rect_mesh(np.array([[lo2[0], lo2[1], z], [hi2[0], lo2[1], z], [hi2[0], hi2[1], z], [lo2[0], hi2[1], z]]),
                              p.color, p.label))
    st.mesh("planar_meshes_initial", to_o3d(init), "Initial planar meshes (one rectangle per primitive)")

    # Vertex translation (walls)
    G = adjacency(wall_prims, wall_prims, pts, args.th_sep)
    vertex_translation(walls, G, th_sep=args.th_sep)
    st.mesh("walls_vertex_translation", to_o3d([rect_mesh(w.corners(), w.prim.color, "wall") for w in walls]),
            "Walls after Vertex Translation (Algorithm 2)")

    ceil_z = [float(pts[p.idx, 2].mean()) for p in horiz if p.label == "ceiling"]
    floor_z = [float(pts[p.idx, 2].mean()) for p in horiz if p.label == "floor"]
    if args.snap_gap > 0:
        # Extension: occluded wall bottoms/tops are snapped to the nearest floor/ceiling.
        for w in walls:
            if floor_z:
                fz = min(floor_z, key=lambda z: abs(z - w.t[0]))
                if abs(w.t[0] - fz) < args.snap_gap:
                    w.t[0] = fz
            if ceil_z:
                cz = min(ceil_z, key=lambda z: abs(z - w.t[1]))
                if abs(w.t[1] - cz) < args.snap_gap:
                    w.t[1] = cz
        st.mesh("walls_snapped", to_o3d([rect_mesh(w.corners(), w.prim.color, "wall") for w in walls]),
                "[Extension] Wall top/bottom snapped to ceiling/floor")

    # Mesh clipping (ceiling / floor)
    smeshes: list[PlanarMesh] = [rect_mesh(w.corners(), w.prim.color, "wall") for w in walls]
    hmeshes: list[PlanarMesh] = []
    Gh = adjacency(horiz, wall_prims, pts, args.th_sep + args.clip_expand)
    for i, p in enumerate(horiz):
        if snap_axis(p.normal, args.axis_tol)[1]:
            z = float(pts[p.idx, 2].mean())
            pieces = clip_horizontal(p, pts, walls, Gh[i], args.th_clip, expand=args.clip_expand,
                                     density_ratio=args.clip_density_ratio)
            hmeshes += [polygon_to_mesh(poly, z, p.color, p.label) for poly in pieces]
        else:
            hmeshes.append(oriented_plane_mesh(p, pts, p.color, p.label))
    for p in prims:
        if p.label == "slanted_ceiling":
            hmeshes.append(oriented_plane_mesh(p, pts, p.color, p.label))
    if hmeshes:
        st.mesh("ceiling_floor_clipped", to_o3d(hmeshes), "Ceiling/floor after Mesh Clipping (Algorithm 3)")
    smeshes += hmeshes
    if args.verbose:
        # Floor-wall contact: vertical gap (wall bottom vs floor) and horizontal gap
        # (wall line vs nearest floor polygon vertex).
        floor_polys = [Polygon(m.vertices[:, :2]) for m in hmeshes if m.label == "floor"]
        floor_u = shapely.unary_union(floor_polys) if floor_polys else None
        fz = floor_z[0] if floor_z else 0.0
        for k, w in enumerate(walls):
            c = w.corners()
            seg = shapely.LineString(c[:2, :2])
            if floor_u is None:
                continue
            # gap: wall foot -> floor polygon. covered: fraction of the wall foot over the floor.
            gap = seg.distance(floor_u)
            covered = seg.intersection(floor_u.buffer(0.05)).length / max(seg.length, 1e-9)
            log(f"  wall#{k:02d} prim#{prims.index(w.prim):02d} len={seg.length:5.2f} "
                f"vgap={w.t[0] - fz:5.2f} hgap={gap:5.2f} foot_on_floor={covered:4.0%} "
                f"floor_clipped_by_this_wall={k in sum((Gh[i] for i, p in enumerate(horiz) if p.label == 'floor'), [])}")
        if floor_u is not None:
            b = floor_u.bounds
            log(f"  floor polygon: area={floor_u.area:.1f} bounds x=[{b[0]:.2f},{b[2]:.2f}] y=[{b[1]:.2f},{b[3]:.2f}]")
    structured = to_o3d(smeshes)
    st.mesh("structured_mesh", structured, f"STRUCTURED mesh ({len(structured.triangles)} faces)")
    log(f"structured mesh: {len(structured.triangles)} faces")

    # Non-structured reconstruction
    if args.ns_plane_margin > 0 and len(structured.triangles):
        # Extension: points lying on the structured surfaces are not objects.
        scene_rc = o3d.t.geometry.RaycastingScene()
        scene_rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(structured))
        dist = scene_rc.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()
        near = (~struct_mask) & (dist < args.ns_plane_margin)
        log(f"non-structured points on structured surfaces removed: {near.sum()}")
        struct_mask = struct_mask | near
    room_lo = np.array([*np.percentile(pts[struct_mask, :2], 0.5, 0), (min(floor_z) if floor_z else 0) - 0.05])
    top = max(ceil_z) if ceil_z and args.scene == "indoor" else (
        float(np.percentile(pts[:, 2], 99)) if args.scene == "outdoor" else args.room_height)
    room_hi = np.array([*np.percentile(pts[struct_mask, :2], 99.5, 0), top + 0.05])
    top_z = float(room_hi[2])
    tsdf_opts = dict(
        tsdf_voxel=args.tsdf_voxel if args.tsdf_voxel > 0 else max(voxel, 0.01),
        trunc_vox=args.tsdf_trunc_vox, res=args.tsdf_res, cam_spacing=args.tsdf_cam_spacing,
        cam_heights=[float(h) for h in args.tsdf_cam_heights.split(",")] if args.tsdf_cam_heights
        else ([0.8, 1.6] if args.scene == "indoor" else [1.6, max(1.6, 0.5 * top_z)]),
        max_depth=args.tsdf_max_depth, weight_min=args.tsdf_weight_min)
    density_opts = None
    if args.ns_method == "density":
        if not GAUSS:
            raise SystemExit("--ns-method density needs a 3DGS ply with scale/rot/opacity")
        # Gaussians in the aligned metric frame: mu' = (R mu + shift) s, Sigma' = s^2 R Sigma R^T.
        mu = (GAUSS["xyz"] @ R.T + shift) * scale
        rot = np.einsum("ij,njk->nik", R, GAUSS["rot"])
        sc = GAUSS["scales"] * scale
        # NON-STRUCTURED gaussians: inside the room, nearest cloud point is NON-STRUCTURED,
        # and not lying on a structured surface.
        sel = ((mu >= room_lo) & (mu <= room_hi)).all(1)
        _, nn = cKDTree(pts).query(mu)
        sel &= ~struct_mask[nn]
        if len(structured.triangles):
            rc = o3d.t.geometry.RaycastingScene()
            rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(structured))
            sel &= rc.compute_distance(o3d.core.Tensor(mu.astype(np.float32))).numpy() >= args.ns_plane_margin
        log(f"density: {sel.sum()}/{len(mu)} gaussians are NON-STRUCTURED")
        vd = args.density_voxel if args.density_voxel > 0 else max(voxel * 0.5, 0.01)
        density_opts = dict(mu=mu[sel], rot=rot[sel], scales=sc[sel], alpha=GAUSS["opacity"][sel],
                            lo=mu[sel].min(0), hi=mu[sel].max(0), vd=vd, level=args.density_level)
    ns_mesh, ns_pcd, ns_dense, cams = reconstruct_nonstructured(
        pts[~struct_mask], rgb_c[~struct_mask], room_lo, room_hi, voxel, args.poisson_depth, args.ns_faces,
        method=args.ns_method, occ_pts=pts[struct_mask], tsdf_opts=tsdf_opts, density_opts=density_opts)
    st.points("nonstructured_points_filtered", np.asarray(ns_pcd.points), np.asarray(ns_pcd.colors),
              "NON-STRUCTURED points (room crop + statistical outlier removal)")
    if cams is not None and len(cams):
        st.points("tsdf_virtual_cameras", cams, np.tile([[0.85, 0.2, 0.2]], (len(cams), 1)),
                  f"TSDF virtual camera positions ({len(cams)} x 6 cube faces)")
    ns_faces = len(ns_mesh.triangles) if ns_mesh is not None else 0
    if ns_mesh is not None and ns_dense is not None:
        ns_dense.compute_vertex_normals()
        label = {"tsdf": "TSDF fusion", "density": "Gaussian density iso-surface"}.get(
            args.ns_method, "Poisson reconstruction")
        st.mesh(f"nonstructured_{args.ns_method}", ns_dense,
                f"{label}, trimmed ({len(ns_dense.triangles)} faces)")
        st.mesh("nonstructured_mesh", ns_mesh, f"NON-STRUCTURED mesh, decimated ({ns_faces} faces)")
    log(f"non-structured mesh: {ns_faces} faces")

    scene = structured + (ns_mesh if ns_mesh is not None else o3d.geometry.TriangleMesh())
    scene.compute_vertex_normals()
    st.mesh("scene_mesh", scene, f"Final scene mesh ({len(scene.triangles)} faces)")
    st.finish()

    o3d.io.write_triangle_mesh(str(out / "structured_mesh.ply"), structured)
    if ns_mesh is not None:
        o3d.io.write_triangle_mesh(str(out / "nonstructured_mesh.ply"), ns_mesh)
    o3d.io.write_triangle_mesh(str(out / "scene_mesh.ply"), scene)
    o3d.io.write_triangle_mesh(str(out / "scene_mesh.obj"), scene, write_triangle_uvs=False)

    # Same mesh in the original 3DGS frame, for overlaying on the splat.
    inv = o3d.geometry.TriangleMesh(scene)
    v = np.asarray(inv.vertices) / scale - shift
    inv.vertices = o3d.utility.Vector3dVector(v @ R)
    inv.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "scene_mesh_original_frame.ply"), inv)

    report = {
        "input": str(args.input),
        "points": int(len(pts)),
        "primitives": len(prims),
        "labels": counts,
        "faces": {"structured": len(structured.triangles), "non_structured": ns_faces,
                  "total": len(scene.triangles)},
        "rmse_m": {
            "structured_points_to_structured_mesh": rmse_to_mesh(structured, pts[struct_mask]),
            "all_points_to_scene_mesh": rmse_to_mesh(scene, pts),
        },
        "scale_raw_to_m": scale,
        "rotation": R.tolist(),
        "params": vars(args),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps({k: report[k] for k in ("labels", "faces", "rmse_m", "seconds")}))


def _colored(pts: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-opacity", type=float, default=0.2)
    ap.add_argument("--max-scale-pct", type=float, default=99.5)
    ap.add_argument("--centers-only", action="store_true", help="use gaussian centers only (no sampling)")
    ap.add_argument("--max-samples-per-gaussian", type=int, default=24)
    ap.add_argument("--sample-budget", type=int, default=4_000_000)
    ap.add_argument("--voxel-div", type=float, default=500.0, help="voxel = robust diagonal / this")
    ap.add_argument("--min-prim-points", type=int, default=300)
    ap.add_argument("--max-planes", type=int, default=120)
    ap.add_argument("--normal-deg", type=float, default=40.0)
    ap.add_argument("--dbscan-eps-vox", type=float, default=6.0, help="connectivity radius in voxels")
    ap.add_argument("--max-misses", type=int, default=30, help="stop RANSAC after this many failed planes")
    ap.add_argument("--ransac-dist-vox", type=float, default=1.5, help="RANSAC inlier distance [voxels]")
    ap.add_argument("--normals", default="auto", choices=["auto", "gaussian", "estimate"],
                    help="point normals: gaussian shortest axis or neighbourhood PCA (auto: outdoor=gaussian)")
    ap.add_argument("--flat-max", type=float, default=-1.0,
                    help="RANSAC only uses points from gaussians with s_min/s_mid <= this "
                         "(0 = off, -1 = 0.3 outdoor / off indoor)")
    ap.add_argument("--up", default="auto", choices=["auto", "x", "y", "z", "-x", "-y", "-z"])
    ap.add_argument("--scene", default="indoor", choices=["indoor", "outdoor"],
                    help="outdoor: floor->ground, wall->facade, ceiling->roof")
    ap.add_argument("--room-height", type=float, default=2.8, help="[indoor] assumed floor-ceiling height [m]")
    ap.add_argument("--scene-height", type=float, default=10.0,
                    help="[outdoor] assumed 98th-percentile height above ground [m]")
    ap.add_argument("--units-per-meter", type=float, default=0.0,
                    help="[outdoor] known scale of the 3DGS (overrides --scene-height)")
    ap.add_argument("--facade-min-height", type=float, default=2.0, help="[outdoor] facade min height [m]")
    ap.add_argument("--roof-min-height", type=float, default=2.5, help="[outdoor] roof min height above ground [m]")
    ap.add_argument("--ground-tol", type=float, default=0.5, help="[outdoor] extra ground planes within this height [m]")
    ap.add_argument("--wall-min-height", type=float, default=1.5)
    ap.add_argument("--slanted-deg", type=float, default=20.0)
    ap.add_argument("--axis-tol", type=float, default=5.0)
    ap.add_argument("--th-sep", type=float, default=0.5)
    ap.add_argument("--th-clip", type=int, default=50)
    ap.add_argument("--snap-gap", type=float, default=1.0)
    ap.add_argument("--clip-density-ratio", type=float, default=0.1,
                    help="clipped piece must have >= this x mean plane density (0 = paper)")
    ap.add_argument("--clip-expand", type=float, default=0.5,
                    help="grow ceiling/floor rectangles by this [m] before Mesh Clipping (0 = paper)")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--merge-gap-vox", type=float, default=25.0, help="max gap (in voxels) when merging fragments")
    ap.add_argument("--ns-method", default="poisson", choices=["poisson", "tsdf", "density"],
                    help="NON-STRUCTURED surface: screened Poisson, TSDF fusion of virtual depth maps, "
                         "or iso-surface of the gaussian density field")
    ap.add_argument("--density-voxel", type=float, default=0.0, help="[density] grid voxel [m] (0 = half cloud voxel)")
    ap.add_argument("--density-level", type=float, default=0.5, help="[density] iso level of the density field")
    ap.add_argument("--tsdf-voxel", type=float, default=0.0, help="[tsdf] voxel size [m] (0 = cloud voxel)")
    ap.add_argument("--tsdf-trunc-vox", type=float, default=4.0, help="[tsdf] truncation [voxels]")
    ap.add_argument("--tsdf-res", type=int, default=384, help="[tsdf] cube face resolution [px]")
    ap.add_argument("--tsdf-cam-spacing", type=float, default=0.75, help="[tsdf] virtual camera grid spacing [m]")
    ap.add_argument("--tsdf-cam-heights", default="", help="[tsdf] comma-separated camera heights [m] "
                    "(default indoor 0.8,1.6 / outdoor 1.6,half scene height)")
    ap.add_argument("--tsdf-max-depth", type=float, default=12.0, help="[tsdf] max integrated depth [m]")
    ap.add_argument("--tsdf-weight-min", type=float, default=1.0,
                    help="[tsdf] min integration weight (number of views) for surface extraction")
    ap.add_argument("--poisson-depth", type=int, default=9)
    ap.add_argument("--ns-faces", type=int, default=30000)
    ap.add_argument("--ns-plane-margin", type=float, default=0.08,
                    help="drop non-structured points closer than this to the structured mesh [m]")
    ap.add_argument("--verbose", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
