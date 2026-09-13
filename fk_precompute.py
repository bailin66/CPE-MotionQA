"""
fk_precompute.py
一次性预计算所有 FK 并缓存到 data/fk_cache/*.npy。
后续训练直接从 npy 读，不再实时算 FK。
"""

from __future__ import annotations
import json, os, time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from path_utils import load_amass_npz
from phase1_fk_qa import forward_kinematics

DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "fk_cache"
JSONL_FILES = [
    "data/qa_output/qa_train_with_neg.jsonl",
    "data/qa_output/qa_val_with_neg.jsonl",
]

def main():
    # 收集所有唯一的 (npz_path, clip_id)
    clips = OrderedDict()
    for fname in JSONL_FILES:
        if not Path(fname).exists():
            print(f"[skip] {fname} 不存在")
            continue
        with open(fname, encoding="utf-8") as f:
            for line in f:
                s = json.loads(line.strip())
                clips[s["clip"]["npz_path"]] = s["clip"]["clip_id"]

    print(f"Unique clips: {len(clips)}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    n_done, n_miss, n_skip = 0, 0, 0
    t0 = time.time()
    for path, cid in clips.items():
        out = CACHE_DIR / f"{cid}.npy"
        if out.exists():
            n_skip += 1
            continue

        npz = load_amass_npz(path)
        if npz is None:
            n_miss += 1
            if n_miss <= 5:
                print(f"  MISSING: {path}")
            continue

        poses = np.asarray(npz["poses"], dtype=np.float64)
        trans = np.asarray(npz["trans"], dtype=np.float64)
        joints = forward_kinematics(poses, trans)          # (T, 22, 3)
        np.save(str(out), joints.astype(np.float32))
        n_done += 1

        if n_done % 500 == 0:
            elapsed = time.time() - t0
            print(f"  {n_done}/{len(clips)}  ({elapsed:.0f}s)")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s.")
    print(f"  computed: {n_done}  skipped (exists): {n_skip}  missing: {n_miss}")
    print(f"  cache dir: {CACHE_DIR.resolve()}")

if __name__ == "__main__":
    main()
