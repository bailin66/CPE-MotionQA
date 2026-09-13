"""
qa_routing.py
BABEL Pose-Evidence QA — 与 qa_type 对应的 head 路由（唯一实现）
"""
from __future__ import annotations

from typing import Tuple


def route_logits(outputs: Tuple, qa_type: str):
    """按 qa_type 选出该样本应使用的 head logits。"""
    logits_yn, logits_bp, logits_dir, logits_temp, logits_ev, _attn = outputs
    if qa_type == "body_part":
        return logits_bp
    if qa_type == "motion_attribute":
        return logits_dir
    if qa_type == "temporal":
        return logits_temp
    return logits_yn
