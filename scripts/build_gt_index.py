"""Build the review index of every AlpaSim catalog clip (GT video + NuRec render + GT BEV review).

One row per clip in AlpaSim's public clip catalogs (2,370 clips). Each clip gets one reference artifact,
preferring the current eval release: 26.01 > 26.04 > 25.05. Its usdz feeds the BEV and its folder's
front-wide mp4 is the NuRec render. Catalogs and suites come from a pinned NVlabs/alpasim commit; the HF
listings need a token with access to both NuRec and PhysicalAI-AV.

  HF_TOKEN=... python scripts/build_gt_index.py --out /mnt/nvme1n1/ad_vla/data/nurec_gt_videos
"""

import argparse
import glob
import os

import httpx
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile

NUREC = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
AV = "nvidia/PhysicalAI-Autonomous-Vehicles"
ALPASIM_COMMIT = "58d2559aa66eed40aca43cb463d866816766f341"
RELEASE_DIRS = {"25.05": "sample_set/25.07_release", "26.01": "sample_set/26.01_release",
                "26.04": "sample_set/26.04_release"}
PREFERENCE = ["26.01", "26.04", "25.05"]
RENDER = "camera_front_wide_120fov.mp4"
MOOP_SCENES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "scenes")


def fetch_alpasim_scenes(meta):
    """Clip catalogs and scene suites from the pinned upstream commit."""
    d = os.path.join(meta, "alpasim_scenes")
    os.makedirs(d, exist_ok=True)
    api = f"https://api.github.com/repos/NVlabs/alpasim/contents/data/scenes/scene_suites?ref={ALPASIM_COMMIT}"
    r = httpx.get(api, timeout=60)
    r.raise_for_status()
    suites = [e["name"] for e in r.json() if e["name"].endswith(".csv")]
    files = ["clip_catalog.csv", "clip_catalog_2505.csv"] + [f"scene_suites/{s}" for s in suites]
    for f in files:
        p = os.path.join(d, os.path.basename(f))
        if not os.path.exists(p):
            r = httpx.get(f"https://raw.githubusercontent.com/NVlabs/alpasim/{ALPASIM_COMMIT}/data/scenes/{f}",
                          timeout=60)
            r.raise_for_status()
            with open(p, "wb") as fh:
                fh.write(r.content)
    catalog = pd.concat(pd.read_csv(os.path.join(d, f), dtype={"hf_revision": str})
                        for f in ("clip_catalog.csv", "clip_catalog_2505.csv"))
    suite_clips = {s[:-4]: set(pd.read_csv(os.path.join(d, s)).clip_id) for s in suites}
    return catalog, suite_clips


def list_nurec(meta, refresh):
    """All files under the catalog releases' sample_set folders, with size and LFS sha256."""
    p = os.path.join(meta, "nurec_files.parquet")
    if os.path.exists(p) and not refresh:
        return pd.read_parquet(p)
    api, rows = HfApi(), []
    for rev, d in RELEASE_DIRS.items():
        for f in api.list_repo_tree(NUREC, repo_type="dataset", revision=rev, path_in_repo=d, recursive=True):
            if isinstance(f, RepoFile):
                rows.append({"rev": rev, "path": f.path, "size": f.size, "sha256": f.lfs.sha256 if f.lfs else None})
    df = pd.DataFrame(rows)
    df.to_parquet(p)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--local-usdz-dir",
                    help="optional directory of already downloaded <uuid>.usdz files (e.g. $SCENE_CACHE/all-usdzs); "
                         "clips without one get a slim usdz from fetch_gt_videos.py")
    ap.add_argument("--runs-dir", default=os.path.join(MOOP_SCENES, "..", "..", "..", "alpasim-runs"),
                    help="directory with shard_suites_*.csv from past AlpaSim runs")
    ap.add_argument("--refresh", action="store_true", help="re-list NuRec files instead of using the cache")
    args = ap.parse_args()
    meta = os.path.join(args.out, "meta")
    os.makedirs(meta, exist_ok=True)

    catalog, suite_clips = fetch_alpasim_scenes(meta)
    assert not catalog.duplicated(["clip_id", "hf_revision"]).any()
    files = list_nurec(meta, args.refresh).set_index(["rev", "path"])
    clip_index = pd.read_parquet(hf_hub_download(AV, "clip_index.parquet", repo_type="dataset",
                                                 local_dir=os.path.join(meta, "av")))
    ratings = pd.read_csv(hf_hub_download(NUREC, "clip_ratings_26.04.csv", repo_type="dataset", revision="26.04",
                                          local_dir=os.path.join(meta, "nurec"))).set_index("clip_id")
    runs = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(args.runs_dir, "shard_suites_*.csv")))
    runs["run"] = runs.test_suite_id.str.replace(r"_sh\d+$", "", regex=True)
    n_runs = runs.groupby("scene_id").run.nunique()
    moop_lists = {os.path.basename(f)[:-4]: set(pd.read_csv(f).scene_id)
                  for f in sorted(glob.glob(os.path.join(MOOP_SCENES, "*.csv")))}

    releases = catalog.groupby("clip_id").hf_revision.agg(lambda s: ";".join(sorted(s)))
    ref = (catalog.assign(pref=catalog.hf_revision.map(PREFERENCE.index))
           .sort_values(["clip_id", "pref"]).drop_duplicates("clip_id"))
    rows = []
    for r in ref.itertuples():
        clip_uuid = r.clip_id.removeprefix("clipgt-")
        usdz = files.loc[(r.hf_revision, r.path)]
        render = files.loc[(r.hf_revision, f"{os.path.dirname(r.path)}/{RENDER}")]
        local = os.path.join(args.local_usdz_dir, f"{r.uuid}.usdz") if args.local_usdz_dir else ""
        in_av = clip_uuid in clip_index.index and bool(clip_index.loc[clip_uuid, "clip_is_valid"])
        rating = ratings.loc[clip_uuid] if clip_uuid in ratings.index else None
        rows.append({
            "clip_id": r.clip_id,
            "clip_uuid": clip_uuid,
            "releases": releases[r.clip_id],
            "release_used": r.hf_revision,
            "uuid_used": r.uuid,
            "usdz_hf_path": r.path,
            "usdz_size": usdz["size"],
            "usdz_sha256": usdz["sha256"],
            "render_hf_path": f"{os.path.dirname(r.path)}/{RENDER}",
            "render_size": render["size"],
            "render_sha256": render["sha256"],
            "local_usdz": local if local and os.path.exists(local) else "",
            "suites": ";".join(s for s in sorted(suite_clips) if r.clip_id in suite_clips[s]),
            "moop_lists": ";".join(s for s in moop_lists if r.clip_id in moop_lists[s]),
            "n_runs": int(n_runs.get(r.clip_id, 0)),
            "excluded_by_eval_filtered": (r.clip_id in suite_clips["public_2601"]
                                          and r.clip_id not in suite_clips["public_2601_eval_filtered"]),
            "in_av": in_av,
            "av_chunk": int(clip_index.loc[clip_uuid, "chunk"]) if in_av else None,
            "quality_score_2604": rating["quality_score"] if rating is not None else None,
            "time_of_day": rating["time_of_day"] if rating is not None else None,
            "ego_speed": rating["ego_speed"] if rating is not None else None,
        })
    df = pd.DataFrame(rows).astype({"av_chunk": "Int64"})
    df.to_csv(os.path.join(args.out, "index.csv"), index=False)

    print(f"index.csv: {len(df)} clips -> {args.out}")
    print("release_used:", df.release_used.value_counts().to_dict())
    print(f"in_av {df.in_av.sum()} | local usdz {(df.local_usdz != '').sum()} | used in runs {(df.n_runs > 0).sum()}"
          f" | excluded_by_eval_filtered {df.excluded_by_eval_filtered.sum()}"
          f" (in runs: {(df.excluded_by_eval_filtered & (df.n_runs > 0)).sum()})")
    print(f"ratings {df.quality_score_2604.notna().sum()} | render total {df.render_size.sum() / 1e9:.1f} GB")
    print("suite sizes:", {s: int(df.suites.str.split(";").apply(lambda x, s=s: s in x).sum()) for s in suite_clips})


if __name__ == "__main__":
    main()
