"""
analysis_config_vs_motion.py
BABEL Pose-Evidence QA — Configuration Evidence / Motion Evidence
=========================================================================
  python analysis_config_vs_motion.py --ckpt runs/full__official/best_model.pt \
                                      --jsonl data/qa_output/qa_val_with_neg.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from babel_pose_evidence_qa_schema import EvidenceKind
from phase4_dataloader import (
    BabelPoseQADataset, EVIDENCE_PARTS, _evidence_multihot,
)
from eval_common import load_extended_model, route_logits, freeze_joints_to_initial
from baseline_max_motion import part_motion_magnitudes, topk_parts, _iou

DEFAULT_VAL = "data/qa_output/qa_val_with_neg.jsonl"

CONFIG = "configuration"
MOTION = "motion"


def sample_group(smp) -> Optional[str]:
    """
    按样本证据条目的 kind 归组，仅对携带真实身体部位的证据生效。
    """
    ev_vec, has_ev = _evidence_multihot(smp.qa)
    if not has_ev:
        return None
    kinds = [ev.kind for ev in smp.qa.evidence if ev.parts]
    if not kinds:
        return None
    n_cfg = sum(k == EvidenceKind.CONFIGURATION for k in kinds)
    n_mot = sum(k == EvidenceKind.MOTION for k in kinds)
    if n_cfg == 0 and n_mot == 0:
        return None
    return CONFIG if n_cfg >= n_mot else MOTION


@torch.no_grad()
def evaluate_grouped(model, ds: BabelPoseQADataset, device, batch_size: int = 32) -> Dict:
    """
    分组统计：full / freeze 两种输入下的 accuracy，以及 evidence head IoU。
    通过 sample_id -> group 的映射把每个样本归到 config / motion。
    """
    id2group = {smp.sample_id: sample_group(smp) for smp in ds.samples}

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=BabelPoseQADataset.collate_fn, num_workers=0)

    # 计数器：group -> {...}
    acc = {CONFIG: defaultdict(int), MOTION: defaultdict(int)}

    for batch in loader:
        if not batch:
            continue
        joints = batch["joints"].to(device)
        mask = batch["mask"].to(device)
        questions = batch["question"]
        ans_idx = batch["answer_idx"]
        qa_types = batch["qa_type"]
        sample_ids = batch["sample_id"]
        ev_t = batch["evidence"].to(device)
        ev_m = batch["has_evidence"]

        out_full = model(joints, questions, mask)
        out_freeze = model(freeze_joints_to_initial(joints), questions, mask)
        logits_ev = out_full[4]
        pred_ev = (torch.sigmoid(logits_ev) > 0.5).cpu()
        tgt_ev = (ev_t > 0.5).cpu()

        for i, (qt, sid) in enumerate(zip(qa_types, sample_ids)):
            g = id2group.get(sid)
            if g is None:
                continue
            aidx = int(ans_idx[i])

            # 准确率（只对有有效答案索引的类型）
            if aidx >= 0:
                pred_full = int(route_logits(out_full, qt)[i:i+1].argmax(-1))
                pred_frz = int(route_logits(out_freeze, qt)[i:i+1].argmax(-1))
                acc[g]["n_ans"] += 1
                acc[g]["full_correct"] += int(pred_full == aidx)
                acc[g]["freeze_correct"] += int(pred_frz == aidx)

            # evidence IoU（只对有证据标注的样本）
            if bool(ev_m[i]):
                p = pred_ev[i].bool()
                t = tgt_ev[i].bool()
                inter = (p & t).sum().item()
                union = (p | t).sum().item()
                acc[g]["iou_sum"] += (inter / union) if union else 0.0
                acc[g]["n_ev"] += 1

    def _summ(d):
        n_ans = d["n_ans"]
        n_ev = d["n_ev"]
        full = d["full_correct"] / n_ans if n_ans else float("nan")
        frz = d["freeze_correct"] / n_ans if n_ans else float("nan")
        return {
            "n_answerable": n_ans,
            "val_acc_full": round(full, 4),
            "val_acc_freeze": round(frz, 4),
            "freeze_gap": round(full - frz, 4) if n_ans else float("nan"),
            "n_evidence": n_ev,
            "evidence_iou_supervised": round(d["iou_sum"] / n_ev, 4) if n_ev else float("nan"),
        }

    return {CONFIG: _summ(acc[CONFIG]), MOTION: _summ(acc[MOTION])}


def maxmotion_iou_by_group(ds: BabelPoseQADataset) -> Dict:
    """每组的 Max-motion baseline IoU（k=GT 部位数）。"""
    out = {CONFIG: [], MOTION: []}
    for smp in ds.samples:
        g = sample_group(smp)
        if g is None:
            continue
        ev_vec, has_ev = _evidence_multihot(smp.qa)
        if not has_ev:
            continue
        gt = {EVIDENCE_PARTS[i] for i, v in enumerate(ev_vec) if v > 0.5}
        if not gt:
            continue
        joints_full = ds._fk_cache.get(smp)
        if joints_full is None:
            continue
        s, e = smp.segments[0].frame_range
        pm = part_motion_magnitudes(joints_full[s:e])
        if pm is None:
            continue
        pred = set(topk_parts(pm, k=len(gt)))
        out[g].append(_iou(pred, gt))

    def _m(x):
        x = [v for v in x if not np.isnan(v)]
        return round(float(np.mean(x)), 4) if x else float("nan")

    return {CONFIG: _m(out[CONFIG]), MOTION: _m(out[MOTION])}


def energy_by_group(ds: BabelPoseQADataset) -> Dict:
    """客观交叉验证：每组平均运动能量（全身关节速度之和的均值）。"""
    out = {CONFIG: [], MOTION: []}
    for smp in ds.samples:
        g = sample_group(smp)
        if g is None:
            continue
        joints_full = ds._fk_cache.get(smp)
        if joints_full is None:
            continue
        s, e = smp.segments[0].frame_range
        seg = joints_full[s:e]
        if len(seg) < 2:
            continue
        centered = seg - seg[:, 0:1, :]
        energy = float(np.linalg.norm(np.diff(centered, axis=0), axis=2).sum())
        out[g].append(energy / max(len(seg) - 1, 1))
    return {
        CONFIG: round(float(np.mean(out[CONFIG])), 4) if out[CONFIG] else float("nan"),
        MOTION: round(float(np.mean(out[MOTION])), 4) if out[MOTION] else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser(description="Configuration vs Motion evidence 分组分析")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--jsonl", default=DEFAULT_VAL)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--check-energy", action="store_true", help="额外按运动能量交叉验证分组")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"[1] 加载模型: {args.ckpt}")
    model, ck = load_extended_model(args.ckpt, device)

    print(f"[2] 加载数据: {args.jsonl}")
    ds = BabelPoseQADataset(args.jsonl)

    # 分组规模
    counts = {CONFIG: 0, MOTION: 0, "none": 0}
    for smp in ds.samples:
        g = sample_group(smp)
        counts[g if g else "none"] += 1
    print(f"    分组样本数: config={counts[CONFIG]}  motion={counts[MOTION]}  "
          f"(无证据未分组={counts['none']})")

    print(f"[3] 分组评测（full vs freeze，evidence IoU）...")
    grouped = evaluate_grouped(model, ds, device, batch_size=args.batch_size)

    print(f"[4] 分组 Max-motion baseline ...")
    mm = maxmotion_iou_by_group(ds)

    energy = energy_by_group(ds) if args.check_energy else None

    # ── 汇总表 ──
    print("\n" + "=" * 74)
    print("Configuration Evidence  vs  Motion Evidence")
    print("=" * 74)
    header = f"{'group':<14}{'n_ans':>7}{'acc_full':>10}{'acc_frz':>9}{'gap':>8}{'ev_IoU':>9}{'maxmot_IoU':>12}"
    print(header)
    print("-" * 74)
    for g, tag in [(CONFIG, "configuration"), (MOTION, "motion")]:
        s = grouped[g]
        print(f"{tag:<14}{s['n_answerable']:>7}{s['val_acc_full']:>10}"
              f"{s['val_acc_freeze']:>9}{s['freeze_gap']:>8}"
              f"{s['evidence_iou_supervised']:>9}{mm[g]:>12}")
    print("-" * 74)
    print("  预期：config 组 freeze gap 小（静态姿势即可答），")
    print("        motion 组 freeze gap 大（冻结后大幅掉分）——两类证据依赖方式不同。")

    if energy:
        print(f"\n  [交叉验证] 平均运动能量: config={energy[CONFIG]}  motion={energy[MOTION]}")
        print("             （config 应显著低于 motion，说明 kind 分组与运动量客观一致）")

    result = {
        "counts": counts,
        "grouped": grouped,
        "maxmotion_iou": mm,
        "energy": energy,
        "checkpoint": {"epoch": ck.get("epoch"), "val_acc": ck.get("val_acc")},
    }
    out_path = Path(args.out) if args.out else Path(args.ckpt).parent / "config_vs_motion_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n报告已写入: {out_path}")


if __name__ == "__main__":
    main()
