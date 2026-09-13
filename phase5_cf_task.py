"""
phase5_cf_task.py
BABEL Pose-Evidence QA — Counterfactual QA 作为"真任务"评测
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import torch

from phase4_dataloader import CFEvalDataset
from eval_common import load_extended_model, route_logits

from phase4_dataloader import (
    CFEvalDataset, _SubsetCFEvalDataset,
    split_by_sequence, split_by_action, split_by_template,
)

SPLIT_FUNCS = {
    "split_by_sequence": split_by_sequence,
    "split_by_action":   split_by_action,
    "split_by_template": split_by_template,
}

DEFAULT_VAL = "data/qa_output/qa_val_with_neg.jsonl"


class CFTaskEvaluator:
    """在 CFEvalDataset 上计算反事实"真任务"的离散翻转/不变正确率。"""

    def __init__(self, model, cf_dataset: CFEvalDataset, device: torch.device):
        self.model = model
        self.ds = cf_dataset
        self.device = device

    @torch.no_grad()
    def _predict(self, joints: torch.Tensor, mask: torch.Tensor,
                 question: str, qa_type: str) -> int:
        out = self.model(joints.unsqueeze(0).to(self.device),
                         [question],
                         mask.unsqueeze(0).to(self.device))
        logits = route_logits(out, qa_type)
        return int(logits.argmax(dim=-1))

    def run(self, max_samples: Optional[int] = None) -> Dict:
        self.model.eval()

        # 计数器
        sens_total = sens_correct = 0
        inv_total = inv_correct = 0
        cond_total = cond_correct = 0          # 原始答对且 sensitivity 翻转正确
        # 按 qa_type 细分（方便论文分类型报告）
        by_type: Dict[str, Dict[str, int]] = {}

        n = len(self.ds) if max_samples is None else min(max_samples, len(self.ds))
        for idx in range(n):
            item = self.ds[idx]
            if item is None or item["n_cf"] == 0:
                continue

            qa_type = item["qa_type"]
            question = item["question"]
            ans_idx = int(item["answer_idx"])

            # 原始预测（用于条件翻转率）
            orig_pred = self._predict(item["joints"], item["mask"], question, qa_type)
            orig_correct = (ans_idx >= 0 and orig_pred == ans_idx)

            bt = by_type.setdefault(qa_type, dict(
                sens_total=0, sens_correct=0, inv_total=0, inv_correct=0))

            for i in range(item["n_cf"]):
                role = int(item["cf_roles"][i])      # 0=sensitivity, 1=invariance
                exp = int(item["cf_expected"][i])    # 期望 answer_idx；-1=未知，跳过
                if exp < 0:
                    continue

                jcf = item["joints_cf"][i]
                pred_cf = self._predict(jcf, item["mask"], question, qa_type)
                hit = int(pred_cf == exp)

                if role == 0:       # sensitivity：期望答案改变
                    sens_total += 1
                    sens_correct += hit
                    bt["sens_total"] += 1
                    bt["sens_correct"] += hit
                    if orig_correct:
                        cond_total += 1
                        cond_correct += hit
                elif role == 1:     # invariance：期望答案不变
                    inv_total += 1
                    inv_correct += hit
                    bt["inv_total"] += 1
                    bt["inv_correct"] += hit

        def _rate(a, b):
            return round(a / b, 4) if b else float("nan")

        report = {
            "n_sensitivity_cf": sens_total,
            "n_invariance_cf": inv_total,
            "n_conditional": cond_total,
            "cf_flip_accuracy_sensitivity": _rate(sens_correct, sens_total),
            "cf_invariance_accuracy": _rate(inv_correct, inv_total),
            "conditional_flip_accuracy": _rate(cond_correct, cond_total),
            "cf_overall_accuracy": _rate(sens_correct + inv_correct,
                                         sens_total + inv_total),
            "by_type": {
                t: {
                    "cf_flip_acc": _rate(v["sens_correct"], v["sens_total"]),
                    "cf_invariance_acc": _rate(v["inv_correct"], v["inv_total"]),
                    "n_sens": v["sens_total"],
                    "n_inv": v["inv_total"],
                }
                for t, v in sorted(by_type.items())
            },
        }
        return report


def print_report(rpt: Dict):
    print("\n" + "=" * 60)
    print("Counterfactual QA 真任务评测（离散答案翻转正确率）")
    print("=" * 60)
    print(f"  sensitivity CF 数 : {rpt['n_sensitivity_cf']}")
    print(f"  invariance  CF 数 : {rpt['n_invariance_cf']}")
    print(f"  条件翻转样本数    : {rpt['n_conditional']}  (原始答对且施加 sensitivity 干预)")
    print()
    print(f"  CF-flip accuracy (sensitivity)      : {rpt['cf_flip_accuracy_sensitivity']}  ← 冻结证据→答案正确改变，越高越好")
    print(f"  CF-invariance accuracy              : {rpt['cf_invariance_accuracy']}  ← 冻结无关部位→答案正确保持，越高越好")
    print(f"  conditional flip accuracy           : {rpt['conditional_flip_accuracy']}  ← 最严格：原来对→改证据→正确翻转")
    print(f"  CF overall accuracy                 : {rpt['cf_overall_accuracy']}")
    print("=" * 60)
    if rpt["by_type"]:
        print("  分类型：")
        for t, v in rpt["by_type"].items():
            print(f"    {t:<16s} flip={v['cf_flip_acc']}(n={v['n_sens']})  "
                  f"invariance={v['cf_invariance_acc']}(n={v['n_inv']})")


def main():
    ap = argparse.ArgumentParser(description="Counterfactual QA 真任务评测")
    ap.add_argument("--ckpt", required=True, help="ExtendedQAModel checkpoint 路径")
    ap.add_argument("--jsonl", default=DEFAULT_VAL, help="评测数据（默认官方 val，held-out）")
    ap.add_argument("--max-samples", type=int, default=None, help="限制样本数（调试用）")
    ap.add_argument("--out", default=None, help="报告输出 json 路径（默认放 ckpt 同目录）")
    ap.add_argument("--split", default=None,
                    choices=["sequence", "action", "template", "official"],
                    help="覆盖 checkpoint 里记录的 split_method（默认自动从 ckpt 读取）")
    ap.add_argument("--jsonl_path", default=None,
                    help="覆盖 checkpoint 里记录的 jsonl_path（用于 sequence/action/template split）")
    ap.add_argument("--val_ratio", type=float, default=None,
                    help="覆盖 checkpoint 里记录的 val_ratio（默认自动从 ckpt 读取）")
    ap.add_argument("--seed", type=int, default=None,
                    help="覆盖 checkpoint 里记录的 seed（默认自动从 ckpt 读取）")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"[1] 加载模型: {args.ckpt}")
    model, ck = load_extended_model(args.ckpt, device)
    print(f"    checkpoint epoch={ck.get('epoch')}  val_acc={ck.get('val_acc')}")

    print(f"[2] 加载 CF 评测集 ...")

    ckpt_cfg = ck.get("cfg", {}) or {}
    ckpt_split_method = ck.get("split_method")

    # 决定这次评测复现哪种 split：优先用命令行显式指定的，否则用 checkpoint 自带的
    if args.split:
        split_method = "official" if args.split == "official" else f"split_by_{args.split}"
    elif ckpt_split_method:
        split_method = ckpt_split_method
    else:
        print("    [warn] checkpoint 里没有 split_method 记录（可能是旧版训练产物），"
              "回退为 official split，请确认这是你期望的行为")
        split_method = "official"

    if split_method == "official":
        val_path = args.jsonl or ckpt_cfg.get("val_jsonl_path", DEFAULT_VAL)
        print(f"    split=official  val_jsonl={val_path}")
        cf_ds = CFEvalDataset(val_path)
    else:
        if split_method not in SPLIT_FUNCS:
            raise ValueError(f"未知 split_method: {split_method}")
        split_fn = SPLIT_FUNCS[split_method]
        jsonl_path = args.jsonl_path or ckpt_cfg.get("jsonl_path")
        val_ratio = args.val_ratio if args.val_ratio is not None else ckpt_cfg.get("val_ratio", 0.15)
        seed = args.seed if args.seed is not None else ckpt_cfg.get("seed", 42)
        if not jsonl_path:
            raise ValueError(
                "checkpoint 里没有记录 jsonl_path，且未通过 --jsonl_path 指定，"
                "无法复现 held-out 划分")
        print(f"    split={split_method}  jsonl_path={jsonl_path}  "
              f"val_ratio={val_ratio}  seed={seed}")
        _, val_ds = split_fn(jsonl_path, val_ratio=val_ratio, seed=seed)
        print(f"    held-out val: {len(val_ds)} 条（与训练时同一批 held-out 动作类别）")
        cf_ds = _SubsetCFEvalDataset(val_ds)

    print(f"[3] 运行 CF 真任务评测 ...")
    evaluator = CFTaskEvaluator(model, cf_ds, device)
    rpt = evaluator.run(max_samples=args.max_samples)
    print_report(rpt)

    out_path = Path(args.out) if args.out else Path(args.ckpt).parent / "cf_task_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rpt, f, indent=2, ensure_ascii=False)
    print(f"\n报告已写入: {out_path}")


if __name__ == "__main__":
    main()
