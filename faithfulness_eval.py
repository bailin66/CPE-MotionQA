"""
faithfulness_eval.py
BABEL Pose-Evidence QA — Faithfulness 评测指标（v2 修订：分类型报告）
===============================================
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from babel_pose_evidence_qa_schema import BODY_PART_TO_JOINTS

# 阈值（可调）
SENSITIVITY_THRESHOLD = 0.10   # Δ > 此值 → 视为"敏感"（hit）
INVARIANCE_THRESHOLD  = 0.05   # Δ < 此值 → 视为"稳定"（stable）

# 6 个身体部位的关节集合（用于 evidence IoU 计算）
PART_JOINT_SETS = {
    name: set(joints)
    for name, joints in BODY_PART_TO_JOINTS.items()
}


# ===========================================================================
# 工具函数
# ===========================================================================

def _get_correct_prob(logits: torch.Tensor, answer_idx: torch.Tensor) -> torch.Tensor:
    """
    返回每个样本"正确答案"对应的概率。
    logits: (B, C)，answer_idx: (B,)，-1 表示未知（跳过）。
    返回 (B,)，-1 的位置填 NaN。
    """
    probs  = F.softmax(logits, dim=-1)                      # (B, C)
    result = torch.full((logits.size(0),), float("nan"))
    valid  = answer_idx >= 0
    if valid.any():
        idx   = answer_idx[valid].unsqueeze(1)               # (n, 1)
        p     = probs[valid].gather(1, idx).squeeze(1)       # (n,)
        result[valid] = p.detach().cpu()
    return result


def _saliency_joint_scores(
    model:   torch.nn.Module,
    joints:  torch.Tensor,        # (1, T, 22, 3) requires_grad
    mask:    torch.Tensor,        # (1, T)
    question: List[str],
    answer_idx: int,
) -> torch.Tensor:
    """
    用 gradient × input saliency 计算各关节的重要性分数。
    返回 (22,) float，值越大表示该关节对答案的贡献越大。
    """
    joints_g = joints.detach().requires_grad_(True)
    logits, _ = model(joints_g, question, mask)
    prob = F.softmax(logits, dim=-1)[0, answer_idx]
    prob.backward()

    grad = joints_g.grad.abs()                              # (1, T, 22, 3)
    # 各关节对 T 帧和 3 个坐标轴求和/平均 → (22,)
    score = (grad * joints.abs().detach())[0].sum(dim=(0, 2))  # (22,)
    return score.detach().cpu()


def _joint_scores_to_part_scores(joint_scores: torch.Tensor) -> Dict[str, float]:
    """(22,) → 6 个身体部位的聚合分数（各部位关节分数均值）。"""
    part_scores = {}
    for part, joints in PART_JOINT_SETS.items():
        idxs = list(joints)
        part_scores[part] = float(joint_scores[idxs].mean())
    return part_scores


def _evidence_iou(
    pred_part_scores: Dict[str, float],
    evidence_parts:   List[str],
    top_k: int = 2,
) -> float:
    """
    模型预测的 top-k 部位 vs 标注证据部位，计算 IoU。
    top_k：取分数最高的几个部位作为预测集合。
    """
    if not evidence_parts:
        return float("nan")
    sorted_parts = sorted(pred_part_scores, key=pred_part_scores.get, reverse=True)
    pred_set = set(sorted_parts[:top_k])
    true_set = set(evidence_parts)
    intersection = len(pred_set & true_set)
    union        = len(pred_set | true_set)
    return intersection / union if union > 0 else 0.0


# ===========================================================================
# 主评测类
# ===========================================================================

class FaithfulnessEvaluator:
    """
    在 CFEvalDataset 上计算所有 faithfulness 指标。

    参数
    ----
    model       : PoseEvidenceQAModel（或任何接受 (joints, questions, mask) 的模型）
    cf_dataset  : CFEvalDataset 实例
    batch_size  : DataLoader batch size（CF 评测时 batch_size=1 最简单）
    compute_saliency : 是否计算证据定位 IoU（需要反向传播，较慢；默认开启）
    """

    def __init__(
        self,
        model,
        cf_dataset,
        batch_size: int = 1,
        compute_saliency: bool = True,
        device=None,
    ):
        self.model    = model
        self.dataset  = cf_dataset
        self.bs       = batch_size
        self.compute_saliency = compute_saliency
        self.device   = device or next(model.parameters()).device

    # ── 每个 CF 样本的逐条 drop ────────────────────────────────────────────
    def _eval_one(self, item: Dict) -> Optional[Dict]:
        """
        单样本评测。返回 dict 包含各 CF 的 Δ，或 None（跳过）。
        """
        ans_idx = int(item["answer_idx"])
        if ans_idx < 0:
            return None   # 不支持的答案类型，跳过

        joints   = item["joints"].unsqueeze(0).to(self.device)   # (1,T,22,3)
        mask     = item["mask"].unsqueeze(0).to(self.device)
        question = [item["question"]]
        n_cf     = item["n_cf"]

        # ① 原始置信度
        with torch.no_grad():
            logits_orig, _ = self.model(joints, question, mask)

        # body_part 答案 (ans_idx 2-5) 需要 6 类头，此处跳过
        if ans_idx >= logits_orig.shape[-1]:
            return None

        p_orig = float(F.softmax(logits_orig, dim=-1)[0, ans_idx])

        # ② 各反事实干预置信度
        cf_drops, cf_roles = [], []
        joints_cf_list = item["joints_cf"]   # (n_cf, T, 22, 3)
        for i in range(n_cf):
            jcf = joints_cf_list[i].unsqueeze(0).to(self.device)
            exp_idx = int(item["cf_expected"][i])
            with torch.no_grad():
                logits_cf, _ = self.model(jcf, question, mask)
            p_cf = float(F.softmax(logits_cf, dim=-1)[0, ans_idx])
            drop = p_orig - p_cf
            cf_drops.append(drop)
            cf_roles.append(int(item["cf_roles"][i]))

        # ③ 证据定位（saliency）
        saliency_iou = float("nan")
        if self.compute_saliency and item.get("evidence_parts"):
            self.model.train()   # 允许梯度
            jg = joints.detach().requires_grad_(True)
            logits_g, _ = self.model(jg, question, mask)
            prob_g = F.softmax(logits_g, dim=-1)[0, ans_idx]
            prob_g.backward()
            grad = jg.grad.abs()
            score = (grad * joints.abs())[0].sum(dim=(0, 2))   # (22,)
            part_scores = _joint_scores_to_part_scores(score.cpu())
            saliency_iou = _evidence_iou(
                part_scores, item["evidence_parts"], top_k=2)
            self.model.eval()

        return {
            "p_orig":       p_orig,
            "cf_drops":     cf_drops,
            "cf_roles":     cf_roles,
            "saliency_iou": saliency_iou,
            "sample_id":    item["sample_id"],
            "qa_type":      item["qa_type"],
        }

    # ── 汇总报告 ──────────────────────────────────────────────────────────
    def run(self, max_samples: Optional[int] = None) -> Dict:
        """
        运行完整评测，返回 summary dict。
        max_samples：None=全量；设置整数用于快速验证。
        """
        self.model.eval()
        results = []

        for idx in range(min(max_samples or len(self.dataset), len(self.dataset))):
            item = self.dataset[idx]
            if item is None or item["n_cf"] == 0:
                continue

            # 为 evidence_parts 字段打补丁（从 dataset 读不到时设为空）
            if "evidence_parts" not in item:
                smp = self.dataset.samples[idx]
                ev_parts = [p for ev in smp.qa.evidence for p in ev.parts]
                item["evidence_parts"] = ev_parts

            r = self._eval_one(item)
            if r is not None:
                results.append(r)

        return self._aggregate(results)

    @staticmethod
    def _aggregate(results: List[Dict]) -> Dict:
        sens_drops, inv_drops, ious = [], [], []
        # v2 新增：按 qa_type 分组的桶，用于分类型报告
        by_type: Dict[str, Dict[str, list]] = {}

        for r in results:
            qt = r.get("qa_type", "unknown")
            bucket = by_type.setdefault(qt, {"sens": [], "inv": [], "iou": []})
            for drop, role in zip(r["cf_drops"], r["cf_roles"]):
                if role == 0:     # sensitivity
                    sens_drops.append(drop)
                    bucket["sens"].append(drop)
                elif role == 1:   # invariance
                    inv_drops.append(drop)
                    bucket["inv"].append(drop)
            if not math.isnan(r["saliency_iou"]):
                ious.append(r["saliency_iou"])
                bucket["iou"].append(r["saliency_iou"])

        def _safe_mean(lst): return float(np.mean(lst)) if lst else float("nan")
        def _hit_rate(lst, thr): return float(np.mean([d > thr for d in lst])) if lst else float("nan")
        def _stab_rate(lst, thr): return float(np.mean([d < thr for d in lst])) if lst else float("nan")

        delta_s = _safe_mean(sens_drops)
        delta_i = _safe_mean(inv_drops)
        ratio   = delta_s / (delta_i + 1e-8) if not math.isnan(delta_s) else float("nan")

        # 逐 qa_type 的明细（同一套指标定义，只是分母/分子换成该类型子集）
        by_type_summary: Dict[str, Dict] = {}
        for qt, bucket in sorted(by_type.items()):
            ds = _safe_mean(bucket["sens"])
            di = _safe_mean(bucket["inv"])
            r_ = ds / (di + 1e-8) if not math.isnan(ds) else float("nan")
            by_type_summary[qt] = {
                "n_sensitivity_cf": len(bucket["sens"]),
                "n_invariance_cf":  len(bucket["inv"]),
                "delta_S":          None if math.isnan(ds) else round(ds, 4),
                "delta_I":          None if math.isnan(di) else round(di, 4),
                "faithfulness_ratio": None if math.isnan(r_) else round(r_, 2),
                "sensitivity_hit_rate":
                    None if math.isnan(_hit_rate(bucket["sens"], SENSITIVITY_THRESHOLD))
                    else round(_hit_rate(bucket["sens"], SENSITIVITY_THRESHOLD), 4),
                "invariance_stability_rate":
                    None if math.isnan(_stab_rate(bucket["inv"], INVARIANCE_THRESHOLD))
                    else round(_stab_rate(bucket["inv"], INVARIANCE_THRESHOLD), 4),
                "evidence_localization_iou":
                    round(_safe_mean(bucket["iou"]), 4) if bucket["iou"] else None,
            }

        summary = {
            # 样本量
            "n_sensitivity_cf":  len(sens_drops),
            "n_invariance_cf":   len(inv_drops),
            "n_saliency_samples": len(ious),
            # 核心指标（全局汇总，向后兼容旧字段名）
            "delta_S":           round(delta_s, 4),
            "delta_I":           round(delta_i, 4),
            "faithfulness_ratio": round(ratio, 2),
            "sensitivity_hit_rate":    round(_hit_rate(sens_drops, SENSITIVITY_THRESHOLD), 4),
            "invariance_stability_rate": round(_stab_rate(inv_drops, INVARIANCE_THRESHOLD), 4),
            "evidence_localization_iou": round(_safe_mean(ious), 4),
            # 按 qa_type 分组的明细
            "by_type": by_type_summary,
        }
        return summary


def print_report(report: Dict):
    print("\n" + "=" * 60)
    print("Faithfulness 评测报告（全局）")
    print("=" * 60)
    print(f"  样本数（sensitivity CF）: {report['n_sensitivity_cf']}")
    print(f"  样本数（invariance CF） : {report['n_invariance_cf']}")
    print(f"  样本数（saliency IoU）  : {report['n_saliency_samples']}")
    print()
    print(f"  Δ_S  (sensitivity drop)       : {report['delta_S']:>7.4f}  ← 越大越好")
    print(f"  Δ_I  (invariance drop)        : {report['delta_I']:>7.4f}  ← 越小越好")
    print(f"  faithfulness ratio  Δ_S/Δ_I   : {report['faithfulness_ratio']:>7.2f}  ← 越大越好")
    print(f"  sensitivity hit rate (>{SENSITIVITY_THRESHOLD:.2f})   : "
          f"{report['sensitivity_hit_rate']:>7.4f}")
    print(f"  invariance stability (<{INVARIANCE_THRESHOLD:.2f})    : "
          f"{report['invariance_stability_rate']:>7.4f}")
    print(f"  evidence localization IoU     : {report['evidence_localization_iou']:>7.4f}")
    print("=" * 60)
    print()
    print("  解读：")
    if not math.isnan(report['faithfulness_ratio']):
        r = report['faithfulness_ratio']
        if r > 3.0:
            print("  ✓ faithfulness ratio > 3：模型确实依赖标注的证据部位。")
        elif r > 1.5:
            print("  ~ faithfulness ratio 1.5–3：有一定的证据依赖，仍有提升空间。")
        else:
            print("  ✗ faithfulness ratio < 1.5：模型可能依赖了非证据捷径。")

    # 分类型明细表
    by_type = report.get("by_type") or {}
    if by_type:
        print("\n" + "=" * 60)
        print("Faithfulness 评测报告（分类型明细）")
        print("=" * 60)
        header = f"  {'qa_type':<18}{'n_sens':>7}{'n_inv':>7}{'Δ_S':>9}{'Δ_I':>9}{'ratio':>8}{'IoU':>8}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for qt, v in by_type.items():
            ds  = "   n/a " if v["delta_S"] is None else f"{v['delta_S']:>9.4f}"
            di  = "   n/a " if v["delta_I"] is None else f"{v['delta_I']:>9.4f}"
            rt  = "   n/a " if v["faithfulness_ratio"] is None else f"{v['faithfulness_ratio']:>8.2f}"
            iou = "   n/a " if v["evidence_localization_iou"] is None else f"{v['evidence_localization_iou']:>8.4f}"
            print(f"  {qt:<18}{v['n_sensitivity_cf']:>7}{v['n_invariance_cf']:>7}{ds}{di}{rt}{iou}")
        print("=" * 60)
        print("  说明：全局 Δ_S/ratio 可能被样本量最大的类型主导（例如 temporal 干预偏弱、")
        print("        样本量又大时会把全局 Δ_S 拉低）。分类型明细能看出具体是哪一类 QA")
        print("        的证据依赖弱，避免被全局平均掩盖。")


# ===========================================================================
# 自检（随机模型）
# ===========================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("Faithfulness 评测流程演示（随机权重模型，v2：含分类型报告）")
    print("=" * 70)

    from phase4_dataloader import CFEvalDataset, MAX_SEG_FRAMES
    from model import PoseEvidenceQAModel

    JSONL = "data/qa_output/trial_samples_with_neg.jsonl"

    import os
    if not os.path.exists(JSONL):
        print(f"[跳过] 找不到 {JSONL}，请先运行 phase3_negatives.py。")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"device: {device}")

        cf_ds = CFEvalDataset(JSONL)
        model = PoseEvidenceQAModel(d_model=256, n_motion_layers=4).to(device)
        model.eval()

        print("\n随机权重模型（Δ_S ≈ Δ_I 是预期结果，说明指标计算本身正确）")
        evaluator = FaithfulnessEvaluator(
            model, cf_ds, batch_size=1,
            compute_saliency=True, device=device)

        # 只跑 50 条（演示用；全量用 max_samples=None）
        report = evaluator.run(max_samples=50)
        print_report(report)
        print("自检完成。随机模型 Δ_S/Δ_I 应接近 1（无偏），训练后期望 >> 1。")
        print("\n  by_type 原始字典（供程序化读取，如写入论文表格脚本）：")
        for qt, v in report["by_type"].items():
            print(f"    {qt}: {v}")
