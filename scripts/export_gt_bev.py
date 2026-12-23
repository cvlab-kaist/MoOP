"""Export the GT BEV of every clip in index.csv: ego trajectory, traffic objects and map exactly as AlpaSim
loads them (alpasim_utils.artifact.Artifact on the clip's reference usdz; the slim usdz from
fetch_gt_videos.py for clips without a local copy). Run with AlpaSim's environment (needs trajdata).

Per clip: bev/<clip_id>.json (review page), bev/<clip_id>.meta.json, bev/<clip_id>.png (static overview)
and thumbs/<clip_id>.jpg (front-wide first frame). bev/summary.csv gathers the meta rows.
Coordinates are AlpaSim's sim frame, whose origin is the ego's first pose (x forward, y left), in meters.
Clips whose usdz is not downloaded yet are skipped; re-run to pick them up.

  ../alpasim/.venv/bin/python scripts/export_gt_bev.py --out /mnt/nvme1n1/ad_vla/data/nurec_gt_videos
"""

import argparse
import glob
import json
import logging
import os
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ["TQDM_DISABLE"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.collections import LineCollection
from PIL import Image

MARGIN_M = 60.0  # map kept within the ego trajectory's bounding box grown by this margin
SIMPLIFY_M = 0.2
FRONT = "camera_front_wide_120fov"
MAP_STYLE = {  # drawn in this order
    "crosswalk": {"color": "#c9c9c9", "lw": 0.8},
    "lane_edge": {"color": "#9a9a9a", "lw": 0.5},
    "lane_center": {"color": "#d0d0d0", "lw": 0.4, "ls": "--"},
    "road_edge": {"color": "#222222", "lw": 1.0},
    "wait_line": {"color": "#d62728", "lw": 1.2},
}


def yaw_from_xyzw(q):  # q: (N, 4) xyzw -> (N,)
    x, y, z, w = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def flat(pts):  # (K, 2) -> [x0, y0, x1, y1, ...] rounded to cm
    return np.round(np.asarray(pts)[:, :2], 2).ravel().tolist()


def clip_lines(pts, region):
    g = shapely.LineString(np.asarray(pts)[:, :2]).simplify(SIMPLIFY_M).intersection(region)
    return [flat(x.coords) for x in getattr(g, "geoms", [g]) if not x.is_empty and len(x.coords) >= 2]


def track(traj, static):
    t = np.asarray(traj.timestamps_us)  # (T,)
    p = np.asarray(traj.positions)  # (T, 3)
    yaw = yaw_from_xyzw(np.asarray(traj.quaternions))  # (T,)
    s = slice(0, 1) if static else slice(None)
    return {"t": t[s].tolist(), "x": np.round(p[s, 0], 2).tolist(), "y": np.round(p[s, 1], 2).tolist(),
            "yaw": np.round(yaw[s], 3).tolist()}


def bev_data(src):
    from alpasim_utils.artifact import Artifact

    a = Artifact(source=src)
    rig = a.rig
    ego = track(rig.trajectory, static=False)
    p = np.stack([ego["x"], ego["y"]], 1)  # (N, 2)
    vc = rig.vehicle_config
    objects = [{"id": k, "cls": o.label_class, "static": bool(o.is_static), "l": round(o.aabb.x, 2),
                "w": round(o.aabb.y, 2), **track(o.trajectory, o.is_static)} for k, o in a.traffic_objects.items()]
    region = shapely.box(*(p.min(0) - MARGIN_M), *(p.max(0) + MARGIN_M))
    groups = {"lane_center": [], "lane_edge": [], "road_edge": [], "wait_line": [], "crosswalk": [], "sign": []}
    n_lanes = 0
    for etype, els in a.map.elements.items():
        for e in els.values():
            if etype.name == "ROAD_LANE":
                parts = clip_lines(e.center.points, region)
                n_lanes += bool(parts)
                groups["lane_center"] += parts
                groups["lane_edge"] += clip_lines(e.left_edge.points, region) + clip_lines(e.right_edge.points, region)
            elif etype.name == "ROAD_EDGE":
                groups["road_edge"] += clip_lines(e.polyline.points, region)
            elif etype.name == "WAIT_LINE":
                groups["wait_line"] += clip_lines(e.polyline.points, region)
            elif etype.name == "PED_CROSSWALK":
                poly = shapely.Polygon(np.asarray(e.polygon.points)[:, :2]).intersection(region)
                if not poly.is_empty and poly.geom_type == "Polygon":
                    groups["crosswalk"].append(flat(poly.exterior.coords))
            elif etype.name == "TRAFFIC_SIGN":
                xy = np.asarray(e.position)[:2]
                if region.contains(shapely.Point(xy)):
                    groups["sign"].append(np.round(xy, 2).tolist())
    cam_ts = next(np.asarray(v) for k, v in rig.camera_frame_timestamps_us.items() if k.split("@")[0] == FRONT)
    with zipfile.ZipFile(src) as z:
        pose_start = json.loads(z.read("data_info.json"))["pose-range"]["start-timestamp_us"]
    speed = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.diff(np.asarray(ego["t"])) * 1e6  # (N-1,) m/s
    dynamic = Counter(o["cls"] for o in objects if not o["static"])
    meta = {"map_source": a.map_source, "n_lanes": n_lanes, "n_objects": len(objects),
            "n_dynamic": sum(dynamic.values()),
            "dynamic_classes": ";".join(f"{c}:{n}" for c, n in dynamic.most_common()),
            "duration_s": round((ego["t"][-1] - ego["t"][0]) / 1e6, 2),
            "ego_path_m": round(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), 1),
            "ego_max_speed_mps": round(float(speed.max()), 1), "pose_start_us": int(pose_start),
            "front_t0_us": int(cam_ts[0]), "n_front_frames": len(cam_ts)}
    data = {"ego": ego, "ego_box": {"l": vc.aabb_x_m, "w": vc.aabb_y_m, "cx": vc.aabb_x_offset_m + vc.aabb_x_m / 2},
            "objects": objects, "map": groups, "front_ts": cam_ts.tolist(), "meta": meta}
    return data, meta


def to_screen(xy):  # sim (x forward, y left) -> plot (right, up) with the ego's initial heading pointing up
    xy = np.asarray(xy).reshape(-1, 2)
    return np.stack([-xy[:, 1], xy[:, 0]], 1)


def render_png(data, title, path):
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    m = data["map"]
    for key, kw in MAP_STYLE.items():
        segs = [to_screen(s) for s in m[key]]
        if segs:
            ax.add_collection(LineCollection(segs, **kw))
    for o in data["objects"]:
        xy = to_screen(np.stack([o["x"], o["y"]], 1))
        if o["static"]:
            ax.plot(*xy[0], "s", color="#bbbbbb", ms=2)
        else:
            ax.plot(xy[:, 0], xy[:, 1], color="#1f77b4", lw=0.7, alpha=0.6)
    e = to_screen(np.stack([data["ego"]["x"], data["ego"]["y"]], 1))
    ax.add_collection(LineCollection(np.stack([e[:-1], e[1:]], 1), array=np.linspace(0, 1, len(e) - 1),
                                     cmap="plasma", lw=2.5))
    ax.plot(*e[0], "o", color="#2ca02c", ms=6)
    ax.plot(*e[-1], "X", color="#d62728", ms=7)
    lo, hi = e.min(0) - 25, e.max(0) + 25
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_thumb(out, clip_id):
    """Front-wide first frame -> thumbs/<clip_id>.jpg (first frames may arrive after the BEV export)."""
    jpg = os.path.join(out, "first_frames", clip_id, f"{FRONT}.jpg")
    dst = os.path.join(out, "thumbs", f"{clip_id}.jpg")
    if os.path.exists(jpg) and not os.path.exists(dst):
        im = Image.open(jpg).convert("RGB")
        im.thumbnail((480, 480))
        im.save(dst, quality=85)


def export(out, row):
    meta_path = os.path.join(out, "bev", f"{row['clip_id']}.meta.json")
    make_thumb(out, row["clip_id"])
    if os.path.exists(meta_path):
        return "done"
    src = row["local_usdz"] if isinstance(row["local_usdz"], str) else os.path.join(out, "slim_usdz",
                                                                                     f"{row['uuid_used']}.usdz")
    if not os.path.exists(src):
        return "waiting"
    data, meta = bev_data(src)
    meta = {"clip_id": row["clip_id"], **meta}
    base = os.path.join(out, "bev", row["clip_id"])
    with open(base + ".json.part", "w") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(base + ".json.part", base + ".json")
    render_png(data, f"{row['clip_id']}  [{meta['map_source']}, {row['release_used']}]", base + ".png")
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    return "exported"


def init_worker():
    logging.disable(logging.WARNING)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips of index.csv (for testing)")
    args = ap.parse_args()
    idx = pd.read_csv(os.path.join(args.out, "index.csv"), dtype={"release_used": str})
    rows = (idx.head(args.limit) if args.limit else idx).to_dict("records")
    for d in ("bev", "thumbs"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    status, errors = Counter(), []
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as ex:
        futs = {ex.submit(export, args.out, r): r["clip_id"] for r in rows}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                status[f.result()] += 1
            except (RuntimeError, ValueError, KeyError, OSError, zipfile.BadZipFile) as e:  # broken scene: record it
                errors.append({"clip_id": futs[f], "error": f"{type(e).__name__}: {e}"})
            if i % 100 == 0 or i == len(rows):
                print(f"[bev] {i}/{len(rows)} {dict(status)} errors {len(errors)}", flush=True)
    with open(os.path.join(args.out, "meta", "errors_bev.json"), "w") as f:
        json.dump(errors, f, indent=1)
    metas = []
    for p in glob.glob(os.path.join(args.out, "bev", "*.meta.json")):
        with open(p) as f:
            metas.append(json.load(f))
    summary = pd.DataFrame(metas).sort_values("clip_id")
    summary.to_csv(os.path.join(args.out, "bev", "summary.csv"), index=False)
    print(f"bev/summary.csv: {len(summary)} clips | map_source {summary.map_source.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
