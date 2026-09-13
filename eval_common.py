"""
eval_common.py
BABEL Pose-Evidence QA — 评测公共工具
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from model import PoseEvidenceQAModel
from train import ExtendedQAModel
from qa_routing import route_logits


def load_extended_model(ckpt_path: str, device: Optional[torch.device] = None):
    """
    从 checkpoint 重建 ExtendedQAModel 并加载权重（eval 模式）。
    返回 (model, checkpoint_dict)。
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"找不到 checkpoint: {ckpt_path}")

    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck.get("cfg", {}) or {}

    base = PoseEvidenceQAModel(
        d_model=cfg.get("d_model", 256),
        n_motion_layers=cfg.get("n_layers", 4),
        n_heads=cfg.get("n_heads", 4),
        dropout=cfg.get("dropout", 0.1),
    ).to(device)

    model = ExtendedQAModel(
        base, dropout=cfg.get("dropout", 0.1), ablation=ck.get("ablation")
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def freeze_joints_to_initial(joints: torch.Tensor) -> torch.Tensor:
    """
    测试期 freeze-to-initial：把整段序列冻结为首帧（第 0 帧一定是真实帧，
    padding 在末尾）。返回与输入同形状的静态姿态序列。
    与 ExtendedQAModel 的 question_only 消融使用完全相同的干预方式。
    """
    T = joints.size(1)
    return joints[:, :1].expand(-1, T, -1, -1).contiguous()
