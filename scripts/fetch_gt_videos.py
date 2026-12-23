"""Download review media for the clips in index.csv (built by build_gt_index.py).

  av      original camera videos (7 cameras + frame timestamps) of the clips in PhysicalAI-AV. Each chunk
          zip stays remote: read its central directory, then one Range GET per member (CRC32-checked).
  render  NuRec front-wide render of every clip (size and sha256 checked).
  usdz    first-frame JPEGs of every clip; for clips without a local usdz also a slim usdz holding only
          the members alpasim_utils.artifact.Artifact reads (metadata, rig, tracks, map).

Finished files are written atomically, so re-running resumes. summary.txt is rewritten at the end.

  HF_TOKEN=... python scripts/fetch_gt_videos.py av --out /mnt/nvme1n1/ad_vla/data/nurec_gt_videos
"""

import argparse
import glob
import hashlib
import io
import json
import os
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import pandas as pd
from huggingface_hub import get_token, hf_hub_url

NUREC = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
AV = "nvidia/PhysicalAI-Autonomous-Vehicles"
CAMS = ["camera_cross_left_120fov", "camera_cross_right_120fov", "camera_front_tele_30fov",
        "camera_front_wide_120fov", "camera_rear_left_70fov", "camera_rear_right_70fov", "camera_rear_tele_30fov"]
SLIM_FILES = {"metadata.yaml", "rig_trajectories.json", "sequence_tracks.json", "data_info.json", "map.xodr"}
SLIM_PREFIXES = ("clipgt/", "map_data/", "fastmap/")
CLIENT = httpx.Client(timeout=300, limits=httpx.Limits(max_connections=128))
AUTH = {"Authorization": f"Bearer {get_token()}"}  # sent to huggingface.co only; httpx drops it on redirect
MISSING, MISSING_LOCK = [], threading.Lock()


def retry(fn, tries=5):
    for k in range(tries):
        try:
            return fn()
        except (httpx.HTTPError, OSError):
            if k == tries - 1:
                raise
            time.sleep(2**k)


class Remote:
    """A file on the hub, read with Range requests against its resolved CDN url."""

    def __init__(self, url):
        r = CLIENT.head(url, headers=AUTH, follow_redirects=True)
        r.raise_for_status()
        self.url, self.size = str(r.url), int(r.headers["content-length"])

    def read(self, start, n):
        if n == 0:
            return b""
        r = CLIENT.get(self.url, headers={"Range": f"bytes={start}-{start + n - 1}"})
        r.raise_for_status()
        if r.status_code != 206 or len(r.content) != n:
            raise OSError(f"bad range response {r.status_code}, {len(r.content)}/{n} bytes")
        return r.content

    def zip_infos(self):
        return {i.filename: i for i in zipfile.ZipFile(io.BufferedReader(_RangeIO(self), 1 << 20)).infolist()}

    def member(self, info):
        n, e = struct.unpack("<HH", self.read(info.header_offset, 30)[26:30])
        data = self.read(info.header_offset + 30 + n + e, info.compress_size)
        if info.compress_type != zipfile.ZIP_STORED or zlib.crc32(data) != info.CRC:
            raise OSError(f"CRC mismatch or compressed member: {info.filename}")
        return data


class _RangeIO(io.RawIOBase):
    def __init__(self, remote):
        self.remote, self.pos = remote, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.remote.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.remote.size - self.pos)
        if n <= 0:
            return 0
        b[:n] = self.remote.read(self.pos, n)
        self.pos += n
        return n


def write_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


def av_job(out, job):
    """One (camera, chunk) zip: fetch the mp4 + timestamps of every requested clip in it."""
    cam, chunk, clips = job
    todo = [(f"{cu}.{cam}{s}", os.path.join(out, "videos", cid, f"{cam}{s}"))
            for cid, cu in clips for s in (".mp4", ".timestamps.parquet")]
    todo = [t for t in todo if not os.path.exists(t[1])]
    if not todo:
        return 0
    url = hf_hub_url(AV, f"camera/{cam}/{cam}.chunk_{chunk:04d}.zip", repo_type="dataset")
    remote = retry(lambda: Remote(url))
    infos = retry(remote.zip_infos)
    n = 0
    for name, dst in todo:
        if name not in infos:
            with MISSING_LOCK:
                MISSING.append({"chunk": chunk, "member": name})
            continue
        data = retry(lambda name=name: remote.member(infos[name]))
        write_atomic(dst, data)
        n += len(data)
    return n


def render_job(out, row):
    dst = os.path.join(out, "render", f"{row.clip_id}.mp4")
    if os.path.exists(dst):
        return 0
    url = hf_hub_url(NUREC, row.render_hf_path, repo_type="dataset", revision=row.release_used)

    def get():
        h = hashlib.sha256()
        with CLIENT.stream("GET", url, headers=AUTH, follow_redirects=True) as r, open(dst + ".part", "wb") as f:
            r.raise_for_status()
            for b in r.iter_bytes(1 << 20):
                h.update(b)
                f.write(b)
        if os.path.getsize(dst + ".part") != row.render_size or h.hexdigest() != row.render_sha256:
            raise OSError(f"size/sha256 mismatch for {row.render_hf_path}")

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    retry(get)
    os.replace(dst + ".part", dst)
    return row.render_size


def slim_members(names):
    keep = [n for n in names if n in SLIM_FILES or n.startswith(SLIM_PREFIXES)]
    if any(n.startswith("fastmap/") for n in names):
        keep.append("mesh_ground.ply")  # Artifact snaps fastmap geometry to the ground mesh
    return keep


def usdz_job(out, row):
    ff_dir = os.path.join(out, "first_frames", row.clip_id)
    slim = os.path.join(out, "slim_usdz", f"{row.uuid_used}.usdz")
    need_slim = not isinstance(row.local_usdz, str)
    if os.path.exists(os.path.join(ff_dir, "frames.json")) and (not need_slim or os.path.exists(slim)):
        return 0
    if need_slim:
        url = hf_hub_url(NUREC, row.usdz_hf_path, repo_type="dataset", revision=row.release_used)
        remote = retry(lambda: Remote(url))
        infos = retry(remote.zip_infos)
        names = list(infos)

        def read(n):
            return retry(lambda: remote.member(infos[n]))
    else:
        z = zipfile.ZipFile(row.local_usdz)
        names, read = z.namelist(), z.read
    nbytes = 0
    if need_slim and not os.path.exists(slim):
        os.makedirs(os.path.dirname(slim), exist_ok=True)
        with zipfile.ZipFile(slim + ".part", "w", zipfile.ZIP_STORED) as zo:
            for n in slim_members(names):
                data = read(n)
                zo.writestr(n, data)
                nbytes += len(data)
        os.replace(slim + ".part", slim)
    stamps = {}
    for n in names:
        if n.startswith("frames/") and n.endswith(".jpeg"):  # frames/<camera>/<timestamp_us>.jpeg
            _, cam, fn = n.split("/")
            data = read(n)
            write_atomic(os.path.join(ff_dir, f"{cam}.jpg"), data)
            stamps[cam] = int(fn.split(".")[0])
            nbytes += len(data)
    write_atomic(os.path.join(ff_dir, "frames.json"), json.dumps(stamps).encode())
    return nbytes


def run(jobs, fn, workers, label, meta):
    t0, done, nbytes, errors = time.time(), 0, 0, []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        for f in as_completed(futs):
            try:
                nbytes += f.result()
            except (httpx.HTTPError, OSError, zipfile.BadZipFile) as e:  # recorded; other jobs keep going
                errors.append({"job": str(futs[f])[:300], "error": f"{type(e).__name__}: {e}"})
            done += 1
            if done % 25 == 0 or done == len(jobs):
                dt = time.time() - t0
                rate = nbytes / 1e6 / dt
                eta = (len(jobs) - done) * dt / done / 60
                print(f"[{label}] {done}/{len(jobs)} jobs, {nbytes / 1e9:.2f} GB, {rate:.1f} MB/s, "
                      f"errors {len(errors)}, ETA {eta:.0f} min", flush=True)
    with open(os.path.join(meta, f"errors_{label}.json"), "w") as f:
        json.dump(errors, f, indent=1)
    if MISSING:
        with open(os.path.join(meta, f"missing_{label}.json"), "w") as f:
            json.dump(MISSING, f, indent=1)
    print(f"[{label}] done in {(time.time() - t0) / 60:.1f} min: {nbytes / 1e9:.2f} GB, "
          f"{len(errors)} errors, {len(MISSING)} missing members")


def dir_size(pattern):
    files = glob.glob(pattern)
    return len(files), sum(os.path.getsize(f) for f in files)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_summary(out, idx):
    av = idx[idx.in_av]
    n_cams = av.clip_id.map(lambda c: len(glob.glob(os.path.join(out, "videos", c, "*.mp4"))))
    nv, sv = dir_size(os.path.join(out, "videos", "*", "*.mp4"))
    nr, sr = dir_size(os.path.join(out, "render", "*.mp4"))
    ns, ss = dir_size(os.path.join(out, "slim_usdz", "*.usdz"))
    ff = [load_json(p) for p in glob.glob(os.path.join(out, "first_frames", "*", "frames.json"))]
    lines = [
        f"clips in index: {len(idx)} (in PhysicalAI-AV: {len(av)}, local usdz: {idx.local_usdz.notna().sum()})",
        (f"original videos: {nv} mp4, {sv / 1e9:.1f} GB | clips with 7 cams {(n_cams == 7).sum()}, "
         f"partial {((n_cams > 0) & (n_cams < 7)).sum()}, none {(n_cams == 0).sum()} (of {len(av)})"),
        f"NuRec renders: {nr}/{len(idx)}, {sr / 1e9:.1f} GB",
        (f"first frames: {len(ff)}/{len(idx)} clips ({sum(len(f) for f in ff)} images, "
         f"{sum(len(f) == 0 for f in ff)} clips without any)"),
        f"slim usdz: {ns}/{idx.local_usdz.isna().sum()}, {ss / 1e9:.1f} GB",
    ]
    for p in sorted(glob.glob(os.path.join(out, "meta", "errors_*.json")) +
                    glob.glob(os.path.join(out, "meta", "missing_*.json"))):
        lines.append(f"{os.path.basename(p)}: {len(load_json(p))}")
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["av", "render", "usdz", "summary"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips of index.csv (for testing)")
    args = ap.parse_args()
    idx = pd.read_csv(os.path.join(args.out, "index.csv"), dtype={"release_used": str, "releases": str})
    sel = idx.head(args.limit) if args.limit else idx
    meta = os.path.join(args.out, "meta")
    if args.what == "av":
        groups = {}
        for r in sel[sel.in_av].itertuples():
            for cam in CAMS:
                groups.setdefault((cam, int(r.av_chunk)), []).append((r.clip_id, r.clip_uuid))
        jobs = [(cam, chunk, clips) for (cam, chunk), clips in sorted(groups.items())]
        run(jobs, lambda j: av_job(args.out, j), args.workers, "av", meta)
    elif args.what == "render":
        run(list(sel.itertuples()), lambda r: render_job(args.out, r), args.workers, "render", meta)
    elif args.what == "usdz":
        run(list(sel.itertuples()), lambda r: usdz_job(args.out, r), args.workers, "usdz", meta)
    write_summary(args.out, idx)


if __name__ == "__main__":
    main()
