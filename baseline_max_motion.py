"""
baseline_max_motion.py
BABEL Pose-Evidence QA — Max-Motion baseline（证据定位）
========================================================

  python baseline_max_motion.py --jsonl data/qa_output/qa_val_with_neg.jsonl
  # 可选：--evidence-report runs/full__official/evidence_report.json
  #       会把模型的有监督/saliency IoU 一并打印出来做对照
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from babel_pose_evidence_qa_schema import BODY_PART_TO_JOINTS
from phase4_dataloader import BabelPoseQADataset, EVIDENCE_PARTS, _evidence_multihot

DEFAULT_VAL = "data/qa_output/qa_val_with_neg.jsonl"


def part_motion_magnitudes(seg_joints: np.ndarray) -> Optional[Dict[str, float]]:
    """
    seg_joints: (L, 22, 3) 片段关节坐标（未 hip-center）。
    返回 6 个身体部位的运动幅度 dict；片段过短返回 None。
    """
    if seg_joints is None or len(seg_joints) < 2:
        return None
    # hip-center：每帧减去 pelvis(关节 0)，得到相对身体的关节位置
    centered = seg_joints - seg_joints[:, 0:1, :]
    # 逐帧位移范数，对时间求和 → 每关节累计运动量 (22,)
    vel = np.linalg.norm(np.diff(centered, axis=0), axis=2)   # (L-1, 22)
    joint_mag = vel.sum(axis=0)                               # (22,)
    part_mag = {}
    for part, joints in BODY_PART_TO_JOINTS.items():
        part_mag[part] = float(joint_mag[list(joints)].mean())
    return part_mag


def topk_parts(part_mag: Dict[str, float], k: int) -> List[str]:
    if k <= 0:
        return []
    ranked = sorted(part_mag, key=part_mag.get, reverse=True)
    return ranked[:k]


def _iou(pred: set, gt: set) -> float:
    if not gt and not pred:
        return float("nan")
    union = pred | gt
    if not union:
        return float("nan")
    return len(pred & gt) / len(union)


def run(jsonl_path: str, fixed_k: int = 2, seed: int = 0) -> Dict:
    ds = BabelPoseQADataset(jsonl_path)
    rng = random.Random(seed)

    iou_matched, iou_fixed, iou_random = [], [], []
    n_used, n_skipped = 0, 0
    all_parts = list(EVIDENCE_PARTS)

    for smp in ds.samples:
        ev_vec, has_ev = _evidence_multihot(smp.qa)
        if not has_ev:
            continue
        gt = {EVIDENCE_PARTS[i] for i, v in enumerate(ev_vec) if v > 0.5}
        if not gt:
            continue

        joints_full = ds._fk_cache.get(smp)   # 复用 FK 缓存
        if joints_full is None:
            n_skipped += 1
            continue
        s, e = smp.segments[0].frame_range
        part_mag = part_motion_magnitudes(joints_full[s:e])
        if part_mag is None:
            n_skipped += 1
            continue

        # ① 公平 k = GT 部位数
        pred_matched = set(topk_parts(part_mag, k=len(gt)))
        iou_matched.append(_iou(pred_matched, gt))
        # ② 固定 k
        pred_fixed = set(topk_parts(part_mag, k=fixed_k))
        iou_fixed.append(_iou(pred_fixed, gt))
        # ③ random top-|gt| 下界
        pred_rand = set(rng.sample(all_parts, min(len(gt), len(all_parts))))
        iou_random.append(_iou(pred_rand, gt))
        n_used += 1

    def _mean(x):
        x = [v for v in x if not np.isnan(v)]
        return round(float(np.mean(x)), 4) if x else float("nan")

    return {
        "n_evaluated": n_used,
        "n_skipped": n_skipped,
        "max_motion_iou_matched_k": _mean(iou_matched),
        "max_motion_iou_fixed_k": _mean(iou_fixed),
        "fixed_k": fixed_k,
        "random_iou_matched_k": _mean(iou_random),
    }


def main():
    ap = argparse.ArgumentParser(description="Max-motion evidence-localization baseline")
    ap.add_argument("--jsonl", default=DEFAULT_VAL, help="评测数据（默认官方 val）")
    ap.add_argument("--fixed-k", type=int, default=2, help="固定 top-k 的 k（默认 2）")
    ap.add_argument("--evidence-report", default=None,
                    help="可选：模型 evidence_report.json，用于并列对照")
    ap.add_argument("--out", default=None, help="报告输出 json（默认 baseline_max_motion_report.json）")
    args = ap.parse_args()

    print("=" * 62)
    print("Max-Motion baseline — 证据定位（最大运动幅度 top-k vs 标注证据）")
    print("=" * 62)
    rpt = run(args.jsonl, fixed_k=args.fixed_k)

    print(f"  评测样本数              : {rpt['n_evaluated']}  (跳过 {rpt['n_skipped']})")
    print(f"  Max-motion IoU (k=GT数) : {rpt['max_motion_iou_matched_k']}  ← baseline 主结果")
    print(f"  Max-motion IoU (k={rpt['fixed_k']})    : {rpt['max_motion_iou_fixed_k']}")
    print(f"  Random    IoU (k=GT数)  : {rpt['random_iou_matched_k']}  ← 下界参照")

    if args.evidence_report and Path(args.evidence_report).exists():
        with open(args.evidence_report, encoding="utf-8") as f:
            ev = json.load(f)
        print("\n  —— 对照模型（来自 evidence_report.json）——")
        print(f"  模型 evidence head IoU (有监督): {ev.get('evidence_iou')}")
        print(f"  模型 exact-match rate         : {ev.get('exact_match')}")
        print("\n  解读：若 Max-motion IoU 明显低于模型有监督 IoU，")
        print("        则「因果证据部位 ≠ 动得最多的部位」得到量化支撑。")

    out_path = Path(args.out) if args.out else Path("baseline_max_motion_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rpt, f, indent=2, ensure_ascii=False)
    print(f"\n报告已写入: {out_path}")


if __name__ == "__main__":
    main()
