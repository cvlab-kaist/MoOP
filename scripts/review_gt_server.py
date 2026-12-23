"""Local review page for AlpaSim clips: original camera video, NuRec render and GT BEV, synced in time.

Serves review_gt.html plus the files written by build_gt_index.py / fetch_gt_videos.py / export_gt_bev.py,
with HTTP Range support so videos can seek. Review decisions are saved to <out>/review.csv.
Binds to localhost; open it through an SSH tunnel:

  python scripts/review_gt_server.py --out /mnt/nvme1n1/ad_vla/data/nurec_gt_videos --port 8765
  ssh -L 8765:localhost:8765 <server>   # then browse http://localhost:8765

Every video gets a per-frame absolute timestamp array (/api/ts) so the page can sync them:
  original camera   AV frame timestamps (clip-relative) + data_info pose start
  26.04 render      same frames as the AV front-wide original
  26.01/25.05 render  the rig's front-wide frame timestamps from the usdz
Browsers without HEVC support get originals transcoded to H.264 on first request (?h264=1, cached).
"""

import argparse
import csv
import json
import os
import re
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_gt.html")
MIME = {".mp4": "video/mp4", ".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png",
        ".html": "text/html; charset=utf-8", ".csv": "text/csv"}
REVIEW_FIELDS = ["clip_id", "decision", "note", "updated_at"]
FRONT = "camera_front_wide_120fov"


class Store:
    def __init__(self, out):
        self.out = out
        self.index = pd.read_csv(os.path.join(out, "index.csv"), dtype={"release_used": str, "releases": str})
        self.release = dict(zip(self.index.clip_id, self.index.release_used, strict=True))
        self.review_path = os.path.join(out, "review.csv")
        self.lock = threading.Lock()
        self.transcode_locks = {}

    def reviews(self):
        if not os.path.exists(self.review_path):
            return {}
        with open(self.review_path, newline="") as f:
            return {r["clip_id"]: r for r in csv.DictReader(f)}

    def save_review(self, clip_id, decision, note):
        if clip_id not in self.release or decision not in ("", "keep", "drop", "unsure"):
            raise ValueError(f"bad review: {clip_id!r} {decision!r}")
        with self.lock:
            rows = self.reviews()
            rows[clip_id] = {"clip_id": clip_id, "decision": decision, "note": note,
                             "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            tmp = self.review_path + ".part"
            with open(tmp, "w", newline="") as f:
                w = csv.DictWriter(f, REVIEW_FIELDS)
                w.writeheader()
                w.writerows(sorted(rows.values(), key=lambda r: r["clip_id"]))
            os.replace(tmp, self.review_path)
            return rows[clip_id]

    def clips(self):
        reviews = self.reviews()
        out = []
        for r in self.index.to_dict("records"):
            c = r["clip_id"]
            meta_path = os.path.join(self.out, "bev", f"{c}.meta.json")
            meta = {}
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
            vdir = os.path.join(self.out, "videos", c)
            cams = sorted(f[:-4] for f in os.listdir(vdir) if f.endswith(".mp4")) if os.path.isdir(vdir) else []
            ff_path = os.path.join(self.out, "first_frames", c, "frames.json")
            frames = {}
            if os.path.exists(ff_path):
                with open(ff_path) as f:
                    frames = json.load(f)
            rv = reviews.get(c, {})
            out.append({
                "clip_id": c, "releases": r["releases"], "release_used": r["release_used"],
                "suites": r["suites"].split(";") if isinstance(r["suites"], str) else [],
                "moop_lists": r["moop_lists"].split(";") if isinstance(r["moop_lists"], str) else [],
                "n_runs": r["n_runs"], "excluded_by_eval_filtered": bool(r["excluded_by_eval_filtered"]),
                "in_av": bool(r["in_av"]),
                "quality_score_2604": None if pd.isna(r["quality_score_2604"]) else r["quality_score_2604"],
                "time_of_day": None if pd.isna(r["time_of_day"]) else r["time_of_day"],
                "ego_speed": None if pd.isna(r["ego_speed"]) else r["ego_speed"],
                "cams": cams, "first_frames": frames,
                "has_render": os.path.exists(os.path.join(self.out, "render", f"{c}.mp4")),
                "has_bev": bool(meta), "has_thumb": os.path.exists(os.path.join(self.out, "thumbs", f"{c}.jpg")),
                "meta": meta, "decision": rv.get("decision", ""), "note": rv.get("note", ""),
            })
        return out

    def av_ts(self, clip_id, cam):
        with open(os.path.join(self.out, "bev", f"{clip_id}.meta.json")) as f:
            pose_start = json.load(f)["pose_start_us"]
        ts = pd.read_parquet(os.path.join(self.out, "videos", clip_id, f"{cam}.timestamps.parquet"))["timestamp"]
        return (ts.to_numpy() + pose_start).tolist()

    def timestamps(self, clip_id, video):
        if video != "render":
            return self.av_ts(clip_id, video)
        if self.release[clip_id] == "26.04":
            return self.av_ts(clip_id, FRONT)
        with open(os.path.join(self.out, "bev", f"{clip_id}.json")) as f:
            return json.load(f)["front_ts"]

    def h264(self, rel):
        """H.264 copy of an original HEVC video, made on first request."""
        dst = os.path.join(self.out, "videos_h264", rel)
        with self.lock:
            lock = self.transcode_locks.setdefault(dst, threading.Lock())
        with lock:
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(self.out, rel), "-vf", "scale=960:-2",
                                "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-an", "-movflags", "+faststart",
                                "-f", "mp4", dst + ".part"], check=True)
                os.replace(dst + ".part", dst)
        return dst


class Handler(BaseHTTPRequestHandler):
    store: Store

    def log_message(self, fmt, *args):  # keep the console quiet; errors still surface via send_error
        pass

    def send_json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path):
        size = os.path.getsize(path)
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", MIME.get(os.path.splitext(path)[1], "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self.send_file(PAGE)
            elif url.path == "/api/clips":
                self.send_json(self.store.clips())
            elif url.path == "/api/ts":
                self.send_json(self.store.timestamps(q["clip"], q["video"]))
            elif url.path.startswith("/media/"):
                rel = os.path.normpath(unquote(url.path[len("/media/"):]))
                path = os.path.join(self.store.out, rel)
                if rel.startswith("..") or os.path.isabs(rel) or not os.path.isfile(path):
                    self.send_error(HTTPStatus.NOT_FOUND)
                elif q.get("h264") == "1" and rel.startswith("videos" + os.sep) and rel.endswith(".mp4"):
                    self.send_file(self.store.h264(rel))
                else:
                    self.send_file(path)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser cancelled a (video) request
        except (FileNotFoundError, KeyError) as e:
            self.send_json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if urlparse(self.path).path != "/api/review":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            self.send_json(self.store.save_review(body["clip_id"], body["decision"], body.get("note", "")))
        except ValueError as e:
            self.send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    Handler.store = Store(args.out)
    print(f"review page: http://{args.host}:{args.port}  (data: {args.out})", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
