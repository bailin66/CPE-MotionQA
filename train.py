"""
train.py
BABEL Pose-Evidence QA -- Training Loop
=========================================

Features:
  - Multi-head model:
      head_yesno     (2类)  action(is_doing) / relation / negatives
      head_bodypart  (6类)  which_part
      head_direction (2类)  motion_attribute (upward/downward)
      head_temporal  (2类)  temporal (先/后)
      head_evidence  (6类multi-label)  evidence prediction
  - Evidence prediction head: 监督信号来自 qa.evidence[].parts，
      BCEWithLogitsLoss，权重 evidence_loss_weight（默认 0.3）。
  - Train/val split: sequence / action / template / official 四种严格划分。
  - Ablation question_only: freeze-to-initial（整段冻结为首帧姿势），
      与反事实干预 CFEvalDataset 里的 freeze_to_initial 保持统一。
  - Differential LR: BERT 2e-5, other params 1e-4
  - Linear warmup + cosine decay
  - Dual checkpoint（仅 full 模型）:
      best_model.pt        -- val accuracy 最优（主表用）
      faith_best_model.pt  -- faithfulness ratio 最优（分析表用）
  - CF margin loss（可选，--cf_loss_weight > 0 开启）：
      使用预计算版 _SubsetCFEvalDataset，每 batch 都算，速度恢复正常。

Usage:
  python train.py                       # full, sequence split
  python train.py --split action
  python train.py --split template
  python train.py --split official
  python train.py --ablation question_only    # freeze motion to initial pose
  python train.py --ablation pose_only        # blank questions
  python train.py --epochs 3 --quick          # smoke test
  python train.py --cf_loss_weight 0.3 --split official --output_dir runs_cfloss
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import itertools

import numpy as np
import torch
torch.backends.cudnn.benchmark = True
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from phase4_dataloader import (
    BabelPoseQADataset, CFEvalDataset, _SubsetCFEvalDataset,
    split_by_sequence, split_by_action, split_by_template,
)
from model import PoseEvidenceQAModel, count_params, N_YES_NO, N_BODYPART
from faithfulness_eval import FaithfulnessEvaluator, print_report
from qa_routing import route_logits   # CF margin loss 用；从这里导入而非 eval_common，
                                        # 避免 train.py <-> eval_common.py 循环 import

# 新增 head 的类别数
N_DIRECTION = 2   # motion_attribute: upward / downward
N_TEMPORAL  = 2   # temporal: 先 / 后（呈现顺序里哪个动作先发生）

# ===========================================================================
# 划分方式派发表
# ===========================================================================
SPLIT_FUNCS = {
    "split_by_sequence": split_by_sequence,
    "split_by_action":   split_by_action,
    "split_by_template": split_by_template,
}
# run 目录后缀，避免不同划分互相覆盖 runs/full
SPLIT_TAG = {
    "split_by_sequence": "seq",
    "split_by_action":   "action",
    "split_by_template": "template",
    "official":          "official",   # 官方 train/val 划分（读两个文件）
}

# ===========================================================================
# Default config
# ===========================================================================
DEFAULT_CFG: Dict = {
    # Data
    "jsonl_path":               "data/qa_output/trial_samples_with_neg.jsonl",
    "train_jsonl_path":         "data/qa_output/qa_train_with_neg.jsonl",  # official 训练集（含负例）
    "val_jsonl_path":           "data/qa_output/qa_val_with_neg.jsonl",    # official 验证集（含负例）
    "val_ratio":                0.15,
    "seed":                     42,
    "split_method":             "split_by_sequence",  # 可被 --split 覆盖
    # Model
    "d_model":                  256,
    "n_layers":                 4,
    "n_heads":                  4,
    "dropout":                  0.1,
    "backbone":                 "transformer",  # transformer / bigru / stgcn
    # Training
    "epochs":                   30,
    "batch_size":               32,
    "lr_bert":                  2e-5,
    "lr_rest":                  1e-4,
    "weight_decay":             1e-4,
    "max_grad_norm":            1.0,
    "warmup_steps":             200,
    "evidence_loss_weight":     0.3,
    "cf_loss_weight":           0.0,   # CF margin loss 权重，默认 0 = 不开启，向后兼容
    "cf_margin":                0.5,   # CF margin loss 的目标间隔
    # Faithfulness eval cadence
    "faithfulness_every":       5,
    "faithfulness_max_samples": 200,
    # Faithfulness-best checkpoint 选择阈值（避免极小分母造成的 ratio 爆炸）
    "faith_min_delta_s":        0.02,
    "faith_min_delta_i":        1e-3,
    # Output
    "output_dir":               "runs",
}

SKIP_IDX       = -1
BODYPART_TYPES = {"body_part"}


# ===========================================================================
# Extended model: base model + 辅助 heads
# ===========================================================================
class ExtendedQAModel(nn.Module):
    """
    Wraps PoseEvidenceQAModel and adds auxiliary heads.

    forward 返回:
      (logits_yn, logits_bp, logits_dir, logits_temp, logits_ev, attn_w)

    Ablation modes:
      "question_only"  -- motion frozen to initial pose (freeze-to-initial)
      "pose_only"      -- questions replaced with empty strings
      None             -- full model (default)
    """

    def __init__(
        self,
        base: PoseEvidenceQAModel,
        dropout: float = 0.1,
        ablation: Optional[str] = None,
    ):
        super().__init__()
        self.base     = base
        self.ablation = ablation

        d      = base.head_yesno[0].in_features   # d_model * 2
        d_half = base.motion_enc.d_model           # d_model

        def _mlp(out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(d, d_half),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_half, out_dim),
            )

        self.head_bodypart  = _mlp(N_BODYPART)     # which_part
        self.head_direction = _mlp(N_DIRECTION)    # motion_attribute (up/down)
        self.head_temporal  = _mlp(N_TEMPORAL)     # temporal (先/后)
        self.head_evidence  = _mlp(N_BODYPART)     # evidence multi-label

    def forward(
        self,
        joints:    torch.Tensor,                    # (B, T, 22, 3)
        questions: List[str],
        mask:      Optional[torch.Tensor] = None,   # (B, T) True=real
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        # Ablation: nullify one modality
        if self.ablation == "question_only":
            # freeze-to-initial：整段冻结为首帧姿势（padding 在末尾，第 0 帧为真实帧）
            # —— 保留静态姿势构型信息（用于"文字→静态姿势→完整运动"模态分解）
            T = joints.size(1)
            joints = joints[:, :1].expand(-1, T, -1, -1).contiguous()
        elif self.ablation == "text_only":
            # 真·纯文本：把骨架完全置零（与 question_only 的"冻结首帧"不同，后者仍泄漏静态姿势构型）
            joints = torch.zeros_like(joints)
            if mask is not None:
                mask = torch.ones_like(mask)
        elif self.ablation == "pose_only":
            questions = [""] * len(questions)

        device = joints.device
        motion_seq, _ = self.base._encode_motion_seq(joints, mask)
        q_feat        = self.base.question_enc(questions, device)
        fused, attn_w = self.base.cross_attn(q_feat, motion_seq, mask)

        logits_yn   = self.base.head_yesno(fused)   # (B, 2)
        logits_bp   = self.head_bodypart(fused)      # (B, 6)
        logits_dir  = self.head_direction(fused)     # (B, 2)
        logits_temp = self.head_temporal(fused)      # (B, 2)
        logits_ev   = self.head_evidence(fused)      # (B, 6) multi-label
        return logits_yn, logits_bp, logits_dir, logits_temp, logits_ev, attn_w

    # Expose BERT vs non-BERT params for differential LR
    def bert_params(self) -> List:
        if self.base.question_enc.use_bert:
            return list(self.base.question_enc.bert.parameters())
        return []

    def non_bert_params(self) -> List:
        bert_ids = {id(p) for p in self.bert_params()}
        return [p for p in self.parameters() if id(p) not in bert_ids]


# ===========================================================================
# Loss routing: pick head based on QA type
# ===========================================================================
def compute_loss_and_pred(
    logits_yn:   torch.Tensor,     # (B, 2)
    logits_bp:   torch.Tensor,     # (B, 6)
    logits_dir:  torch.Tensor,     # (B, 2)
    logits_temp: torch.Tensor,     # (B, 2)
    answer_idx:  torch.Tensor,     # (B,)  -- SKIP_IDX for open-ended types
    qa_types:    List[str],
) -> Tuple[Optional[torch.Tensor], List[int]]:
    """
    Route each sample to the correct head and compute cross-entropy.
    Samples with answer_idx == SKIP_IDX (what_doing) are skipped.
    Returns: (mean loss or None, list of predicted indices)
    """
    losses: List[torch.Tensor] = []
    preds:  List[int]          = []

    for i, qt in enumerate(qa_types):
        aidx = int(answer_idx[i])
        if aidx == SKIP_IDX:
            preds.append(SKIP_IDX)
            continue

        if qt == "body_part":
            logits = logits_bp[i:i+1]
        elif qt == "motion_attribute":
            logits = logits_dir[i:i+1]
        elif qt == "temporal":
            logits = logits_temp[i:i+1]
        else:                                   # action(is_doing) / relation / negatives
            logits = logits_yn[i:i+1]

        losses.append(F.cross_entropy(logits, answer_idx[i:i+1]))
        preds.append(int(logits.argmax(dim=-1)))

    loss = torch.stack(losses).mean() if losses else None
    return loss, preds


# ===========================================================================
# Evidence head: loss + IoU utilities
# ===========================================================================
def compute_evidence_loss(
    logits_ev: torch.Tensor,    # (B, 6)
    ev_target: torch.Tensor,    # (B, 6) multi-hot float32
    ev_mask:   torch.Tensor,    # (B,) bool — True=该样本有 evidence 标注
) -> Optional[torch.Tensor]:
    """只在有 evidence 标注的样本上计算 BCEWithLogitsLoss。"""
    if ev_mask.sum() == 0:
        return None
    bce = F.binary_cross_entropy_with_logits(
        logits_ev, ev_target, reduction="none").mean(dim=1)
    return (bce * ev_mask.float()).sum() / ev_mask.float().sum().clamp(min=1)


@torch.no_grad()
def evidence_iou_batch(
    logits_ev: torch.Tensor,    # (B, 6)
    ev_target: torch.Tensor,    # (B, 6) multi-hot float32
    ev_mask:   torch.Tensor,    # (B,) bool
    thresh: float = 0.5,
) -> Tuple[float, int]:
    """对有 evidence 标注的样本计算 IoU。返回 (sum_iou, count)。"""
    pred  = torch.sigmoid(logits_ev) > thresh
    tgt   = ev_target > 0.5
    inter = (pred & tgt).sum(1).float()
    union = (pred | tgt).sum(1).float().clamp(min=1e-8)
    iou   = inter / union
    return iou[ev_mask].sum().item(), int(ev_mask.sum().item())


@torch.no_grad()
def evaluate_evidence_head(
    model:  ExtendedQAModel,
    loader: DataLoader,
    device: torch.device,
    thresh: float = 0.5,
) -> Dict:
    """在整个 loader 上评测 evidence head 的 IoU 和 exact-match。"""
    model.eval()
    iou_sum, n, exact = 0.0, 0, 0

    for batch in loader:
        if not batch:
            continue
        joints    = batch["joints"].to(device)
        mask      = batch["mask"].to(device)
        questions = batch["question"]
        ev_t      = batch["evidence"].to(device)
        ev_m      = batch["has_evidence"].to(device)

        if ev_m.sum() == 0:
            continue

        _, _, _, _, logits_ev, _ = model(joints, questions, mask)

        pred = torch.sigmoid(logits_ev) > thresh
        tgt  = ev_t > 0.5

        inter = (pred & tgt).sum(1).float()
        union = (pred | tgt).sum(1).float().clamp(min=1e-8)
        iou   = inter / union

        iou_sum += iou[ev_m].sum().item()
        exact   += ((pred == tgt).all(1) & ev_m).sum().item()
        n       += int(ev_m.sum().item())

    return {
        "evidence_iou": iou_sum / max(n, 1),
        "exact_match":  exact   / max(n, 1),
        "n_evaluated":  n,
    }


def compute_cf_margin_loss(
    model:    ExtendedQAModel,
    cf_batch: Dict,
    device:   torch.device,
    cfg:      Dict,
) -> Optional[torch.Tensor]:
    joints    = cf_batch["joints"].to(device)
    mask      = cf_batch["mask"].to(device)
    questions = cf_batch["question"]
    qa_types  = cf_batch["qa_type"]

    # 收集所有 sensitivity 且 cf_expected 已知的 CF 样本，一次 forward；
    # 每条样本记下自己的 qa_type，稍后各自路由到对应 head。
    cf_joints, cf_mask, cf_questions, cf_expected_list, cf_qtypes = [], [], [], [], []
    for i, qt in enumerate(qa_types):
        n_cf = int(cf_batch["n_cf"][i])
        if n_cf == 0:
            continue
        roles_i = cf_batch["cf_roles"][i]
        exp_i   = cf_batch["cf_expected"][i]
        jcf_i   = cf_batch["joints_cf"][i]
        for k in range(n_cf):
            if int(roles_i[k]) != 0:        # 只用 sensitivity（0），与 phase5 的 role==0 一致
                continue
            exp_ans = int(exp_i[k])
            if exp_ans < 0:                  # 未知/不支持，如实跳过——与 phase5 的
                continue                     # `if exp < 0: continue` 完全同一条件
            cf_joints.append(jcf_i[k])
            cf_mask.append(mask[i])          # CF 干预不改变 mask（不是 text_only 消融）
            cf_questions.append(questions[i])
            cf_expected_list.append(exp_ans)
            cf_qtypes.append(qt)

    if not cf_joints:
        return None

    jcf_batch  = torch.stack(cf_joints).to(device)
    mcf_batch  = torch.stack(cf_mask).to(device)
    outputs_cf = model(jcf_batch, cf_questions, mcf_batch)   # 6 元组

    losses = []
    for i, qt in enumerate(cf_qtypes):
        logits_i = route_logits(outputs_cf, qt)[i]           # (C,) 该样本对应 head 的 logits
        exp = cf_expected_list[i]
        if exp >= logits_i.size(-1):
            continue   # 极端保护：越界则跳过而不是报错
        target_logit  = logits_i[exp]
        other_logits  = torch.cat([logits_i[:exp], logits_i[exp + 1:]])
        gap  = target_logit - other_logits.max()
        losses.append(F.relu(cfg["cf_margin"] - gap))

    if not losses:
        return None
    return torch.stack(losses).mean()


# ===========================================================================
# LR Scheduler: linear warmup + cosine decay
# ===========================================================================
class WarmupCosineScheduler:
    def __init__(
        self,
        optimizer:    torch.optim.Optimizer,
        warmup_steps: int,
        total_steps:  int,
        base_lrs:     List[float],
    ):
        self.optimizer    = optimizer
        self.warmup_steps = max(warmup_steps, 1)
        self.total_steps  = max(total_steps, warmup_steps + 1)
        self.base_lrs     = base_lrs
        self._step        = 0

    def step(self):
        self._step += 1
        s = self._step
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            if s <= self.warmup_steps:
                pg["lr"] = base_lr * s / self.warmup_steps
            else:
                progress = (s - self.warmup_steps) / (self.total_steps - self.warmup_steps)
                pg["lr"] = base_lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    def get_lrs(self) -> List[float]:
        return [pg["lr"] for pg in self.optimizer.param_groups]


# ===========================================================================
# Utilities
# ===========================================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _acc_stats(preds: List[int], aidx_cpu: List[int], qa_types: List[str]):
    """Helper: count correct/valid, accumulate per-type counts."""
    n_correct, n_valid = 0, 0
    tc: Dict[str, int] = {}
    tt: Dict[str, int] = {}
    for qt, pred, aidx in zip(qa_types, preds, aidx_cpu):
        if aidx == SKIP_IDX:
            continue
        n_valid  += 1
        correct   = int(pred == aidx)
        n_correct += correct
        tt[qt]    = tt.get(qt, 0) + 1
        tc[qt]    = tc.get(qt, 0) + correct
    return n_correct, n_valid, tc, tt


def _faith_is_valid(delta_s: float, delta_i: float, cfg: Dict) -> bool:
    """faithfulness-best 选择用：只在 delta_S / delta_I 都处于"有效区间"时才算数。"""
    if math.isnan(delta_s) or math.isnan(delta_i):
        return False
    return delta_s >= cfg["faith_min_delta_s"] and delta_i >= cfg["faith_min_delta_i"]


# ===========================================================================
# Training epoch
# ===========================================================================
def train_epoch(
    model:     ExtendedQAModel,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    device:    torch.device,
    cfg:       Dict,
    cf_loader: Optional[DataLoader] = None,   # 新增：CF margin loss 的数据源
) -> Dict:
    model.train()
    total_loss = 0.0
    n_correct = n_valid = n_batches = 0

    cf_iter = None
    if cf_loader is not None and cfg["cf_loss_weight"] > 0:
        cf_iter = itertools.cycle(cf_loader)

    for batch in loader:
        if not batch:
            continue

        joints    = batch["joints"].to(device)
        mask      = batch["mask"].to(device)
        questions = batch["question"]
        ans_idx   = batch["answer_idx"].to(device)
        qa_types  = batch["qa_type"]
        ev_target = batch["evidence"].to(device)
        ev_mask   = batch["has_evidence"].to(device)

        logits_yn, logits_bp, logits_dir, logits_temp, logits_ev, _ = model(
            joints, questions, mask)

        # 主 loss（answer 分类，按 qa_type 路由）
        loss_ans, preds = compute_loss_and_pred(
            logits_yn, logits_bp, logits_dir, logits_temp, ans_idx, qa_types)

        # 辅助 loss（evidence head）
        loss_ev = compute_evidence_loss(logits_ev, ev_target, ev_mask)

        # 组合 loss
        loss = None
        if loss_ans is not None:
            loss = loss_ans
        if loss_ev is not None:
            ev_term = cfg["evidence_loss_weight"] * loss_ev
            loss = ev_term if loss is None else loss + ev_term

        # CF margin loss（预计算后每 batch 都算，速度正常）
        if cf_iter is not None:
            try:
                cf_batch = next(cf_iter)
            except StopIteration:
                cf_iter = itertools.cycle(cf_loader)
                cf_batch = next(cf_iter)

            loss_cf = compute_cf_margin_loss(model, cf_batch, device, cfg)
            if loss_cf is not None:
                cf_term = cfg["cf_loss_weight"] * loss_cf
                loss = cf_term if loss is None else loss + cf_term

        if loss is not None:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            n_batches  += 1

        nc, nv, _, _ = _acc_stats(preds, ans_idx.cpu().tolist(), qa_types)
        n_correct += nc
        n_valid   += nv

    return {
        "loss":     total_loss / max(n_batches, 1),
        "accuracy": n_correct  / max(n_valid, 1),
    }


# ===========================================================================
# Validation epoch
# ===========================================================================
@torch.no_grad()
def val_epoch(
    model:  ExtendedQAModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict:
    model.eval()
    total_loss = 0.0
    n_correct = n_valid = n_batches = 0
    type_correct: Dict[str, int] = {}
    type_total:   Dict[str, int] = {}
    iou_sum, iou_cnt = 0.0, 0

    for batch in loader:
        if not batch:
            continue

        joints    = batch["joints"].to(device)
        mask      = batch["mask"].to(device)
        questions = batch["question"]
        ans_idx   = batch["answer_idx"].to(device)
        qa_types  = batch["qa_type"]
        ev_target = batch["evidence"].to(device)
        ev_mask   = batch["has_evidence"].to(device)

        logits_yn, logits_bp, logits_dir, logits_temp, logits_ev, _ = model(
            joints, questions, mask)

        # val loss 只含 answer loss，保持与之前训练可比
        loss, preds = compute_loss_and_pred(
            logits_yn, logits_bp, logits_dir, logits_temp, ans_idx, qa_types)

        if loss is not None:
            total_loss += loss.item()
            n_batches  += 1

        # evidence IoU 累加（独立统计，不影响 val loss）
        s_iou, c_iou = evidence_iou_batch(logits_ev, ev_target, ev_mask)
        iou_sum += s_iou
        iou_cnt += c_iou

        nc, nv, tc, tt = _acc_stats(preds, ans_idx.cpu().tolist(), qa_types)
        n_correct += nc
        n_valid   += nv
        for qt in tt:
            type_total[qt]   = type_total.get(qt, 0) + tt[qt]
            type_correct[qt] = type_correct.get(qt, 0) + tc.get(qt, 0)

    per_type = {
        qt: round(type_correct.get(qt, 0) / max(type_total[qt], 1), 4)
        for qt in type_total
    }

    macro_acc = round(sum(per_type.values()) / len(per_type), 4) if per_type else 0.0
    return {
        "loss":      total_loss / max(n_batches, 1),
        "accuracy":  n_correct  / max(n_valid, 1),
        "per_type":  per_type,
        "macro_acc": macro_acc,
        "ev_iou":    iou_sum    / max(iou_cnt, 1),
    }


# ===========================================================================
# Main
# ===========================================================================
def main(cfg: Dict, ablation: Optional[str], quick: bool = False):
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_method = cfg["split_method"]
    if split_method != "official" and split_method not in SPLIT_FUNCS:
        raise ValueError(f"未知 split_method: {split_method}，"
                         f"可选 {list(SPLIT_FUNCS) + ['official']}")
    split_tag = SPLIT_TAG[split_method]

    base_name = ablation if ablation else "full"
    run_name  = f"{base_name}__{split_tag}"
    if quick:
        run_name += "_quick"
    out_dir = Path(cfg["output_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # faithfulness-best 只对 full 模型有意义
    track_faith = (ablation is None)

    print("=" * 70)
    print(f"BABEL Pose-Evidence QA -- Training  [{run_name}]")
    print("=" * 70)
    print(f"  device   : {device}")
    print(f"  output   : {out_dir}")
    print(f"  epochs   : {cfg['epochs']}  batch: {cfg['batch_size']}")
    print(f"  ev_weight: {cfg['evidence_loss_weight']}")
    print(f"  cf_weight: {cfg['cf_loss_weight']}  (margin={cfg['cf_margin']})")
    print(f"  backbone : {cfg.get('backbone', 'transformer')}")
    print(f"  split    : {split_method}")
    print(f"  dual-ckpt: {'on (val-acc + faithfulness)' if track_faith else 'off (ablation)'}")
    if ablation:
        abl_desc = {
            "question_only": "freeze-to-initial (static pose, no motion)",
            "text_only":     "skeleton zeroed (pure text-only baseline)",
            "pose_only":     "blank questions (no text)",
        }.get(ablation, ablation)
        print(f"  ablation : {ablation}  [{abl_desc}]")

    # ── Dataset ────────────────────────────────────────────────────────────
    if split_method == "official":
        train_path = cfg["train_jsonl_path"]
        val_path   = cfg["val_jsonl_path"]
        if not Path(train_path).exists() or not Path(val_path).exists():
            raise FileNotFoundError(
                f"official split 需要两个文件：{train_path} 和 {val_path}。\n"
                f"请先分别运行：\n"
                f"  python phase1_gen_qa.py --babel-split train\n"
                f"  python phase1_gen_qa.py --babel-split val\n"
                f"  python phase3_negatives.py --split train\n"
                f"  python phase3_negatives.py --split val")
        print(f"\n[Data] Official split: train={train_path}  val={val_path}")
        train_ds = BabelPoseQADataset(train_path)
        val_ds   = BabelPoseQADataset(val_path)
    else:
        split_fn = SPLIT_FUNCS[split_method]
        print(f"\n[Data] Loading dataset (split={split_method}, no train/val leakage) ...")
        train_ds, val_ds = split_fn(
            cfg["jsonl_path"],
            val_ratio=cfg["val_ratio"],
            seed=cfg["seed"],
        )

    if quick:
        train_ds.samples = train_ds.samples[:320]
        val_ds.samples   = val_ds.samples[:80]
        print(f"  [quick mode] Truncated to train={len(train_ds.samples)} "
              f"val={len(val_ds.samples)}")

    n_train, n_val = len(train_ds), len(val_ds)
    print(f"  train: {n_train}   val: {n_val}")

    # 评测统一直接复用 val_ds（已经是严格 held-out 的子集）
    full_ds = val_ds
    cf_ds   = _SubsetCFEvalDataset(val_ds)   # 默认 precompute_cf=False，评测省内存

    # CF 训练子集（仅当 cf_loss_weight>0 时才用得到）：开启预计算
    cf_train_ds = None
    if cfg["cf_loss_weight"] > 0:
        print("[CF Precompute] 准备 CF 训练子集（预计算模式）...")
        cf_train_ds = _SubsetCFEvalDataset(train_ds, precompute_cf=True)
        if len(cf_train_ds) == 0:
            print("  [warn] train 集里没有带 CF 标注的样本，cf_loss_weight 不会生效")
            cf_train_ds = None

    train_sampler = train_ds.get_balanced_sampler()
    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], sampler=train_sampler,
        collate_fn=BabelPoseQADataset.collate_fn, num_workers=2,
        persistent_workers=True)
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False,
        collate_fn=BabelPoseQADataset.collate_fn, num_workers=2,
        persistent_workers=True)
    full_loader_ev = DataLoader(
        full_ds, batch_size=cfg["batch_size"], shuffle=False,
        collate_fn=BabelPoseQADataset.collate_fn, num_workers=2,
        persistent_workers=True)
    cf_train_loader = None
    if cf_train_ds is not None:
        cf_train_loader = DataLoader(
            cf_train_ds, batch_size=cfg["batch_size"], shuffle=True,
            collate_fn=CFEvalDataset.collate_fn, num_workers=0)

    # ── Model ──────────────────────────────────────────────────────────────
    print("\n[Model] Initializing ...")
    base_model = PoseEvidenceQAModel(
        d_model         = cfg["d_model"],
        n_motion_layers = cfg["n_layers"],
        n_heads         = cfg["n_heads"],
        dropout         = cfg["dropout"],
        backbone        = cfg.get("backbone", "transformer"),
    ).to(device)
    model = ExtendedQAModel(
        base_model, dropout=cfg["dropout"], ablation=ablation
    ).to(device)

    total, trainable = count_params(model)
    print(f"  Total params    : {total / 1e6:.1f}M")
    print(f"  Trainable params: {trainable / 1e6:.1f}M")

    # ── Optimizer + Scheduler ──────────────────────────────────────────────
    total_steps  = cfg["epochs"] * max(len(train_loader), 1)
    warmup_steps = min(cfg["warmup_steps"], total_steps // 2)

    param_groups = [{"params": model.non_bert_params(), "lr": cfg["lr_rest"]}]
    bert_params  = model.bert_params()
    if bert_params:
        param_groups.append({"params": bert_params, "lr": cfg["lr_bert"]})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg["weight_decay"])
    base_lrs  = [pg["lr"] for pg in optimizer.param_groups]
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps, total_steps, base_lrs)

    print(f"  LR (rest / BERT): {cfg['lr_rest']:.0e} / {cfg['lr_bert']:.0e}")
    print(f"  Steps: {total_steps}  warmup: {warmup_steps}")

    # ── Faithfulness evaluator (uses model.base for yes_no logit routing) ──
    evaluator = FaithfulnessEvaluator(
        model.base, cf_ds,
        batch_size=1, compute_saliency=False, device=device)

    # ── Training loop ───────────────────────────────────────────────────────
    best_val_acc  = 0.0
    best_faith: Optional[Dict] = None
    log_rows: List[Dict] = []

    print(f"\n{'Ep':>3}  {'T-Loss':>7}  {'T-Acc':>6}  "
          f"{'V-Loss':>7}  {'V-Acc':>6}  {'V-Mac':>6}  {'E-IoU':>6}  "
          f"{'Δ_S':>7}  {'Δ_I':>7}  {'ratio':>6}  {'t/s':>5}")
    print("-" * 80)

    for epoch in range(cfg["epochs"]):
        t0 = time.time()

        train_m = train_epoch(model, train_loader, optimizer, scheduler, device, cfg,
                               cf_loader=cf_train_loader)
        val_m   = val_epoch(model, val_loader, device)

        delta_s = delta_i = ratio = float("nan")
        is_faith_epoch = (epoch + 1) % cfg["faithfulness_every"] == 0 or epoch == cfg["epochs"] - 1
        if is_faith_epoch:
            rpt     = evaluator.run(max_samples=cfg["faithfulness_max_samples"])
            delta_s = rpt["delta_S"]
            delta_i = rpt["delta_I"]
            ratio   = rpt["faithfulness_ratio"]

        dt     = time.time() - t0
        ds_str = f"{delta_s:7.4f}" if not math.isnan(delta_s) else "    n/a"
        di_str = f"{delta_i:7.4f}" if not math.isnan(delta_i) else "    n/a"
        rt_str = f"{ratio:6.2f}"   if not math.isnan(ratio)   else "   n/a"

        print(f"{epoch+1:>3}  {train_m['loss']:>7.4f}  {train_m['accuracy']:>6.4f}  "
              f"{val_m['loss']:>7.4f}  {val_m['accuracy']:>6.4f}  {val_m['macro_acc']:>6.4f}  "
              f"{val_m['ev_iou']:>6.4f}  "
              f"{ds_str}  {di_str}  {rt_str}  {dt:>5.1f}s")

        # Save best checkpoint (by val accuracy) —— 主表
        if val_m["accuracy"] > best_val_acc:
            best_val_acc = val_m["accuracy"]
            torch.save({
                "epoch":        epoch + 1,
                "state_dict":   model.state_dict(),
                "val_acc":      best_val_acc,
                "cfg":          cfg,
                "ablation":     ablation,
                "split_method": split_method,
                "selection":    "val_acc",
            }, out_dir / "best_model.pt")

        # Save best-faithfulness checkpoint（full 模型）—— 分析表
        if track_faith and is_faith_epoch and _faith_is_valid(delta_s, delta_i, cfg):
            if best_faith is None or ratio > best_faith["ratio"]:
                best_faith = {
                    "epoch":   epoch + 1,
                    "ratio":   ratio,
                    "delta_S": delta_s,
                    "delta_I": delta_i,
                    "val_acc": val_m["accuracy"],
                }
                torch.save({
                    "epoch":        epoch + 1,
                    "state_dict":   model.state_dict(),
                    "val_acc":      val_m["accuracy"],
                    "faith_ratio":  ratio,
                    "delta_S":      delta_s,
                    "delta_I":      delta_i,
                    "cfg":          cfg,
                    "ablation":     ablation,
                    "split_method": split_method,
                    "selection":    "faithfulness",
                }, out_dir / "faith_best_model.pt")

        log_rows.append({
            "epoch":      epoch + 1,
            "train_loss": round(train_m["loss"], 4),
            "train_acc":  round(train_m["accuracy"], 4),
            "val_loss":   round(val_m["loss"], 4),
            "val_acc":    round(val_m["accuracy"], 4),
            "val_macro_acc": val_m["macro_acc"],
            "ev_iou":     round(val_m["ev_iou"], 4),
            "per_type":   val_m["per_type"],
            "delta_S":    None if math.isnan(delta_s) else round(delta_s, 4),
            "delta_I":    None if math.isnan(delta_i) else round(delta_i, 4),
            "ratio":      None if math.isnan(ratio)   else round(ratio,   4),
            "lr":         scheduler.get_lrs(),
        })

    # ── Save log ────────────────────────────────────────────────────────────
    with open(out_dir / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(log_rows, f, indent=2, ensure_ascii=False)

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    if track_faith and best_faith is not None:
        print(f"Best faithfulness ratio: {best_faith['ratio']:.2f} "
              f"(epoch {best_faith['epoch']}, val_acc {best_faith['val_acc']:.4f})")
    print(f"Log  -> {out_dir / 'train_log.json'}")
    print(f"Model-> {out_dir / 'best_model.pt'}")

    # ── Per-type accuracy (last epoch) ─────────────────────────────────────
    print("\nValidation accuracy by QA type (last epoch):")
    for qt, acc in sorted(val_m["per_type"].items()):
        bar = "█" * int(acc * 20)
        print(f"  {qt:<22s}: {acc:.4f}  {bar}")

    overall_bar = "█" * int(val_m["accuracy"]  * 20)
    macro_bar   = "█" * int(val_m["macro_acc"] * 20)
    print(f"  {'overall (weighted)':<22s}: {val_m['accuracy']:.4f}  {overall_bar}")
    print(f"  {'macro average':<22s}: {val_m['macro_acc']:.4f}  {macro_bar}")

    # ── 通用：对一个 checkpoint 做完整评测（faithfulness + evidence）────────
    def _final_eval(ckpt_path: Path, save_suffix: str) -> Optional[Dict]:
        if not ckpt_path.exists():
            return None
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        feval = FaithfulnessEvaluator(
            model.base, cf_ds,
            batch_size=1, compute_saliency=True, device=device)
        frpt = feval.run(max_samples=None)
        print_report(frpt)
        with open(out_dir / f"faithfulness_report{save_suffix}.json", "w", encoding="utf-8") as f:
            json.dump(frpt, f, indent=2)

        ev = evaluate_evidence_head(model, full_loader_ev, device)
        sal_iou = next(
            (v for k, v in frpt.items()
             if isinstance(v, (int, float)) and "iou" in k.lower()),
            float("nan"),
        )
        print(f"\n  evidence head IoU (supervised) : {ev['evidence_iou']:.4f}  ← 有监督")
        print(f"  evidence head IoU (saliency)   : {sal_iou:.4f}  ← 无监督（梯度显著性）")
        print(f"  exact-match rate               : {ev['exact_match']:.4f}")
        print(f"  evaluated samples              : {ev['n_evaluated']}")
        with open(out_dir / f"evidence_report{save_suffix}.json", "w", encoding="utf-8") as f:
            json.dump(ev, f, indent=2)

        return {
            "epoch":     int(ck.get("epoch", -1)),
            "val_acc":   float(ck.get("val_acc", float("nan"))),
            "ratio":     float(frpt.get("faithfulness_ratio", float("nan"))),
            "delta_S":   float(frpt.get("delta_S", float("nan"))),
            "delta_I":   float(frpt.get("delta_I", float("nan"))),
            "sup_iou":   float(ev["evidence_iou"]),
            "sal_iou":   float(sal_iou),
            "exact":     float(ev["exact_match"]),
        }

    # ── 主表：val-acc-best checkpoint ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("主表评测：val-accuracy 最优 checkpoint (best_model.pt)")
    print("=" * 70)
    main_stats = _final_eval(out_dir / "best_model.pt", "")

    # ── 分析表：faithfulness-best checkpoint（仅 full 模型）─────────────────
    faith_stats = None
    if track_faith and best_faith is not None and (out_dir / "faith_best_model.pt").exists():
        print("\n" + "=" * 70)
        print("分析表评测：faithfulness 最优 checkpoint (faith_best_model.pt)")
        print("=" * 70)
        faith_stats = _final_eval(out_dir / "faith_best_model.pt", "_faithbest")

    # ── accuracy-faithfulness trade-off 对比 ───────────────────────────────
    if faith_stats is not None and main_stats is not None:
        print("\n" + "=" * 70)
        print("Accuracy–Faithfulness Trade-off（双 checkpoint 对比）")
        print("=" * 70)
        print(f"{'checkpoint':<22}{'epoch':>6}{'val_acc':>9}{'ratio':>8}"
              f"{'ΔS':>8}{'ΔI':>8}{'sup_IoU':>9}")
        print("-" * 70)
        print(f"{'val-acc best (主表)':<22}{main_stats['epoch']:>6}"
              f"{main_stats['val_acc']:>9.4f}{main_stats['ratio']:>8.2f}"
              f"{main_stats['delta_S']:>8.4f}{main_stats['delta_I']:>8.4f}"
              f"{main_stats['sup_iou']:>9.4f}")
        print(f"{'faithfulness best (分析)':<22}{faith_stats['epoch']:>6}"
              f"{faith_stats['val_acc']:>9.4f}{faith_stats['ratio']:>8.2f}"
              f"{faith_stats['delta_S']:>8.4f}{faith_stats['delta_I']:>8.4f}"
              f"{faith_stats['sup_iou']:>9.4f}")
        print("-" * 70)
        if faith_stats["epoch"] == main_stats["epoch"]:
            print("  说明：两者选到同一个 epoch —— 本次训练里 val-acc 与 faithfulness 峰值重合。")
        else:
            print("  说明：主表用 val-acc 最优（accuracy 视角），分析表用 faithfulness 最优")
            print("        （证据忠实度视角）。二者不在同一 epoch，正体现 accuracy–faithfulness")
            print("        trade-off；汇报时主结果用主表，faithfulness 分析用分析表。")
    elif track_faith and best_faith is None:
        print(f"\n[note] 整个训练过程没有出现有效的 faithfulness 评测点"
              f"（要求 Δ_S≥{cfg['faith_min_delta_s']} 且 Δ_I≥{cfg['faith_min_delta_i']}），")
        print("       未生成 faithfulness-best checkpoint；分析表回退为与主表相同。")

    print("\nDone.")
    print(f"  主表  : {out_dir/'faithfulness_report.json'} , {out_dir/'evidence_report.json'}")
    if faith_stats is not None:
        print(f"  分析表: {out_dir/'faithfulness_report_faithbest.json'} , "
              f"{out_dir/'evidence_report_faithbest.json'}")


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BABEL Pose-Evidence QA model")
    parser.add_argument(
        "--ablation",
        choices=["question_only", "text_only", "pose_only"],
        default=None,
        help="Ablation: freeze motion to initial (question_only), "
             "zero out skeleton for a true text-only baseline (text_only), "
             "or blank questions (pose_only)",
    )
    parser.add_argument(
        "--split",
        choices=["sequence", "action", "template", "official"],
        default=None,
        help="Train/val split strategy (default: sequence). "
             "sequence=按 clip_id, action=按动作类别, template=按模板族, "
             "official=读 BABEL 官方 train/val 两个文件",
    )
    parser.add_argument(
        "--train-jsonl", type=str, default=None,
        help="Override train_jsonl_path (used when --split official)",
    )
    parser.add_argument(
        "--val-jsonl", type=str, default=None,
        help="Override val_jsonl_path (used when --split official)",
    )
    parser.add_argument("--epochs",     type=int, default=None, help="Override epoch count")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output dir")
    parser.add_argument(
        "--ev_weight", type=float, default=None,
        help="Override evidence_loss_weight (default 0.3)",
    )
    parser.add_argument(
        "--cf_loss_weight", type=float, default=None,
        help="CF margin loss 权重（0=不开启，默认）",
    )
    parser.add_argument(
        "--cf_margin", type=float, default=None,
        help="CF margin loss 的目标间隔（默认 0.5）",
    )
    parser.add_argument(
        "--backbone", type=str, default=None,
        choices=["transformer", "bigru", "stgcn"],
        help="Motion encoder backbone (default: transformer)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test: 400 samples, 3 epochs",
    )
    parser.add_argument("--jsonl_path", type=str, default=None,
                        help="Override jsonl_path (used for sequence/action/template split)")
    args = parser.parse_args()

    cfg = dict(DEFAULT_CFG)
    if args.split:
        cfg["split_method"] = "official" if args.split == "official" else f"split_by_{args.split}"
    if args.train_jsonl:
        cfg["train_jsonl_path"] = args.train_jsonl
    if args.val_jsonl:
        cfg["val_jsonl_path"] = args.val_jsonl
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.ev_weight is not None:
        cfg["evidence_loss_weight"] = args.ev_weight
    if args.cf_loss_weight is not None:
        cfg["cf_loss_weight"] = args.cf_loss_weight
    if args.cf_margin is not None:
        cfg["cf_margin"] = args.cf_margin
    if args.backbone:
        cfg["backbone"] = args.backbone
    if args.quick:
        cfg["epochs"]                   = 3
        cfg["faithfulness_every"]       = 1
        cfg["faithfulness_max_samples"] = 50
    if args.jsonl_path:
        cfg["jsonl_path"] = args.jsonl_path

    main(cfg, ablation=args.ablation, quick=args.quick)
