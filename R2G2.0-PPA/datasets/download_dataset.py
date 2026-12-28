#!/usr/bin/env python3
"""Download and SHA256-verify R2G2.0-PPA dataset editions from GitHub Releases.

Supports downloading:
  - --edition core           : R2G2.0-PPA-Core (1,618 5-view designs + labels & manifests)
  - --edition stress         : R2G2.0-PPA-Stress (88 industrial pure-violation 5-view designs up to 1.28M gates)
  - --edition all            : Both Core and Stress editions
  - --include-postgp         : Optional Post-GP (3_3_place_gp) 22D+4D+kNN feature pack for Core
  - --extract                : Decompress and verify extracted directory trees (requires zstd and tar)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MANIFESTS_DIR = HERE / "manifests"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_concat(parts: list[Path]) -> str:
    h = hashlib.sha256()
    for p in parts:
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def download_component(repo: str, release_tag: str, comp: dict[str, Any], out_dir: Path, extract: bool) -> None:
    base_url = f"https://github.com/{repo}/releases/download/{release_tag}/"
    part_paths: list[Path] = []
    for part in comp["parts"]:
        fname = str(part["filename"])
        expected_bytes = int(part["bytes"])
        expected_sha = str(part["sha256"])
        target = out_dir / fname

        if target.is_file() and target.stat().st_size == expected_bytes and sha256_file(target) == expected_sha:
            print(f"[Verified cached] {fname} ({expected_bytes / 1e9:.3f} GB)", flush=True)
        else:
            tmp = target.with_suffix(target.suffix + ".partial")
            print(f"[Downloading] {fname} ({expected_bytes / 1e9:.3f} GB) ...", flush=True)
            req = urllib.request.Request(base_url + fname, headers={"User-Agent": "R2G2.0-PPA-Downloader"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fout:
                while True:
                    buf = resp.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    fout.write(buf)
            actual_bytes = tmp.stat().st_size
            actual_sha = sha256_file(tmp)
            if actual_bytes != expected_bytes or actual_sha != expected_sha:
                raise RuntimeError(
                    f"Checksum mismatch for {fname}: bytes={actual_bytes}/{expected_bytes}, sha={actual_sha}/{expected_sha}"
                )
            os.replace(tmp, target)
            print(f"[Verified] {fname}", flush=True)
        part_paths.append(target)

    stream_sha = sha256_concat(part_paths)
    if stream_sha != comp["stream_sha256"]:
        raise RuntimeError(f"Combined stream SHA256 mismatch for {comp['archive_name']}")

    if extract:
        print(f"[Extracting] {comp['archive_name']} -> {out_dir} ...", flush=True)
        if len(part_paths) == 1:
            p_zst = subprocess.Popen(["zstd", "-d", "-c", str(part_paths[0])], stdout=subprocess.PIPE)
            assert p_zst.stdout is not None
            p_tar = subprocess.Popen(["tar", "-xf", "-", "-C", str(out_dir)], stdin=p_zst.stdout)
            p_zst.stdout.close()
            rc = [p_tar.wait(), p_zst.wait()]
        else:
            p_cat = subprocess.Popen(["cat", *[str(p) for p in part_paths]], stdout=subprocess.PIPE)
            assert p_cat.stdout is not None
            p_zst = subprocess.Popen(["zstd", "-d", "-c"], stdin=p_cat.stdout, stdout=subprocess.PIPE)
            p_cat.stdout.close()
            assert p_zst.stdout is not None
            p_tar = subprocess.Popen(["tar", "-xf", "-", "-C", str(out_dir)], stdin=p_zst.stdout)
            p_zst.stdout.close()
            rc = [p_tar.wait(), p_zst.wait(), p_cat.wait()]
        if any(code != 0 for code in rc):
            raise RuntimeError(f"Extraction failed for {comp['archive_name']} with return codes {rc}")
        print(f"[Extracted OK] {comp['archive_name']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edition", choices=["core", "stress", "all"], default="core")
    ap.add_argument("--include-postgp", action="store_true", help="Also download optional Post-GP 22D pack (Core)")
    ap.add_argument("--output-dir", type=Path, default=HERE, help="Directory to store archives and extracted datasets")
    ap.add_argument("--extract", action="store_true", help="Extract verified archives after download")
    args = ap.parse_args()

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    editions = ["core", "stress"] if args.edition == "all" else [args.edition]
    for ed in editions:
        mf_path = MANIFESTS_DIR / f"release_manifest_{ed}.json"
        meta = json.loads(mf_path.read_text(encoding="utf-8"))
        repo = str(meta["repo"])
        tag = str(meta["release_tag"])
        comps = meta["components"]
        print(f"\n=== Edition: {meta['edition']} (release {tag}) ===", flush=True)
        download_component(repo, tag, comps["manifests_labels"], out_dir, args.extract)
        download_component(repo, tag, comps["synth_graphs_5views"], out_dir, args.extract)
        if ed == "core" and args.include_postgp and "postgp_feature_pack" in comps:
            download_component(repo, tag, comps["postgp_feature_pack"], out_dir, args.extract)

    print("\nAll requested R2G2.0-PPA dataset assets verified cleanly.", flush=True)


if __name__ == "__main__":
    main()
