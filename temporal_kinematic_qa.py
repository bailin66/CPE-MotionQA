"""
temporal_kinematic_qa.py
"""

from __future__ import annotations
import hashlib
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from babel_pose_evidence_qa_schema import (
    QASample, QAPair, MotionClip, MotionSegment, Evidence, Counterfactual,
    QAType, AnswerType, EvidenceKind, EvidenceSource,
    InterventionType, ExpectedEffect, CFRole, CFValidation, QuestionSource,
)
from phase1_fk_qa import (
    PELVIS, HEAD, NECK, L_WRIST, R_WRIST, L_ANKLE, R_ANKLE,
)

# ===========================================================================
# 阈值 / 常量
# ===========================================================================
MIN_HALF_FRAMES = 8          # 每半段至少要有这么多帧，否则统计量太不稳定
MIN_SEG_FRAMES_TEMPORAL = 2 * MIN_HALF_FRAMES

SPEED_RATIO_THRESHOLD = 1.30       # 两半平均速度比值 >= 此值才判定"明显更快"
HEIGHT_EXTREMUM_MARGIN_FRAMES = 5  # 极值点离中点(局部帧)至少要有这么远，避免擦边
HEIGHT_EXTREMUM_MIN_RANGE_M = 0.05 # 整个片段该量的极差至少要有这么大，避免噪声

# v7 新增：evidence 联证判定复用同一速度比值阈值；extremum 联证判定用一个
# 比"擦边判定"更宽松的窗口（联证关节的峰值不需要逐帧对齐，允许有一定滞后）
CORROBORATION_RATIO_THRESHOLD = SPEED_RATIO_THRESHOLD
EXTREMUM_CORR_WINDOW_FRAMES = 10

# v7 新增：每个 segment 最多保留几条 temporal QA（跨 speed_half / extremum_half
# 候选池统一限流），避免 temporal 在总样本里的占比失控
MAX_TEMPORAL_PER_SEGMENT = 2

# 参与 speed_half 的候选关节：(描述用于问题文本, joint_idx, 对应 body_part)
_SPEED_JOINT_CANDIDATES: List[Tuple[str, int, str]] = [
    ("right hand", R_WRIST, "right_arm"),
    ("left hand",  L_WRIST, "left_arm"),
    ("right foot", R_ANKLE, "right_leg"),
    ("left foot",  L_ANKLE, "left_leg"),
]

# 参与 extremum_half 的候选量：(描述用于问题文本, joint_idx, 对应 body_part)
_HEIGHT_JOINT_CANDIDATES: List[Tuple[str, int, str]] = [
    ("pelvis height", PELVIS, "torso"),
    ("head height",   HEAD,   "head"),
]

# v7 新增：extremum_half 的"联证候选"——检查这些部位是否在同一时间窗口附近
# 也出现同种极值（同为 max 或同为 min），命中就把对应 body part 计入 evidence
_EXTREMUM_CORR_CANDIDATES: Dict[str, List[Tuple[str, int]]] = {
    "torso": [("left_leg", L_ANKLE), ("right_leg", R_ANKLE)],   # pelvis height ↔ 双踝
    "head":  [("torso", PELVIS)],                                # head height ↔ 骨盆
}

# v7 新增：invariance CF 目标部位的"简单规则表"（先用规则跑通 v7；后续如需
# 更精确，可替换成跨样本统计出的关节间速度相关系数矩阵，选相关性最低的部位，
# 接口不变——两个字典的 key 是 evidence 主部位，value 是要冻结的 invariance 部位）。
SPEED_INVARIANCE_TARGET: Dict[str, str] = {
    "right_arm": "head",
    "left_arm":  "head",
    "right_leg": "head",
    "left_leg":  "head",
}
EXTREMUM_INVARIANCE_TARGET: Dict[str, str] = {
    "torso": "left_arm",   # pelvis height 的 evidence 主部位是 "torso"
    "head":  "left_arm",
}

# ===========================================================================
# 问法模板池（与 phase1_fk_qa.py 的 v5 风格一致：每个子类型 3 种问法）
# ===========================================================================
SPEED_HALF_QUESTION_TEMPLATES: List[str] = [
    "Does the {joint} move faster during the first half or the second half of this segment?",
    "Is the {joint} moving quicker in the first half or the second half of this segment?",
    "Which part of this segment has faster {joint} movement, the first half or the second half?",
]

EXTREMUM_MAX_QUESTION_TEMPLATES: List[str] = [
    "Does the {measure} reach its highest point during the first half or the second half of this segment?",
    "Is the {measure} at its peak in the first half or the second half of this segment?",
    "During which part of this segment does the {measure} reach its maximum, the first half or the second half?",
]

EXTREMUM_MIN_QUESTION_TEMPLATES: List[str] = [
    "Does the {measure} reach its lowest point during the first half or the second half of this segment?",
    "Is the {measure} at its lowest in the first half or the second half of this segment?",
    "During which part of this segment does the {measure} reach its minimum, the first half or the second half?",
]

OPTIONS_HALF = ["the first half", "the second half"]


def _pick_template_variant(key: str, n_variants: int) -> int:
    """与 phase1_fk_qa.py 完全同构：MD5 确定性选模板，跨进程/重跑稳定可复现。"""
    if n_variants <= 1:
        return 0
    h = int(hashlib.md5(key.encode()).hexdigest(), 16)
    return h % n_variants


# ===========================================================================
# 辅助：把一个片段切成前半/后半两个真实 MotionSegment
# ===========================================================================
def _split_segment_half(seg: MotionSegment, clip_id: str, fps: float
                         ) -> Tuple[MotionSegment, MotionSegment, int]:
    """
    返回 (seg_first_half, seg_second_half, mid_frame_global)。
    proc_label 原样保留原片段的 proc_label（用于 split_by_action 分组，
    不进入问题文本）。
    """
    s, e = seg.frame_range
    mid = s + (e - s) // 2
    t_s, t_e = seg.time_range
    t_mid = t_s + (t_e - t_s) * (mid - s) / max(1, (e - s))

    seg_first = MotionSegment(
        segment_id=f"{clip_id}_seg_{s}_half1",
        frame_range=(s, mid),
        time_range=(t_s, t_mid),
        proc_label=seg.proc_label,
        act_cat=seg.act_cat,
    )
    seg_second = MotionSegment(
        segment_id=f"{clip_id}_seg_{s}_half2",
        frame_range=(mid, e),
        time_range=(t_mid, t_e),
        proc_label=seg.proc_label,
        act_cat=seg.act_cat,
    )
    return seg_first, seg_second, mid


def _compute_half_speeds(
    joints_full: np.ndarray, fps: float, s: int, mid: int, e: int, joint_idx: int,
) -> Optional[Tuple[float, float]]:
    """给定一个 segment 的前/后半段边界，算某关节在两半的平均速度 (m/s)。"""
    pos_first = joints_full[s:mid, joint_idx]
    pos_second = joints_full[mid:e, joint_idx]
    if len(pos_first) < 2 or len(pos_second) < 2:
        return None
    speed_first = np.linalg.norm(np.diff(pos_first, axis=0), axis=1).mean() * fps
    speed_second = np.linalg.norm(np.diff(pos_second, axis=0), axis=1).mean() * fps
    return speed_first, speed_second


def _local_extremum_idx(series: np.ndarray, kind: str) -> int:
    return int(np.argmax(series)) if kind == "max" else int(np.argmin(series))


# ===========================================================================
# 子类型 1：speed_half —— 前半段 vs 后半段，某关节平均速度谁更快
# ===========================================================================
def _gen_speed_half_for_joint(
    joints_full: np.ndarray, fps: float,
    clip: MotionClip, seg: MotionSegment,
    joint_desc: str, joint_idx: int, part: str,
    split: str,
) -> Optional[QASample]:
    s, e = seg.frame_range
    if e - s < MIN_SEG_FRAMES_TEMPORAL:
        return None

    seg_first, seg_second, mid = _split_segment_half(seg, clip.clip_id, fps)

    res = _compute_half_speeds(joints_full, fps, s, mid, e, joint_idx)
    if res is None:
        return None
    speed_first, speed_second = res

    lo, hi = sorted([speed_first, speed_second])
    if hi < 1e-8:
        return None   # 整段几乎不动，没有有意义的"谁更快"可问
    if lo >= 1e-8 and (hi / lo) < SPEED_RATIO_THRESHOLD:
        return None   # 两半都有速度、但差异不够明显，跳过（避免擦边样本）
    # lo < 1e-8 且 hi >= 1e-8：一半几乎静止、另一半明显在动，是最典型的有效案例，
    # 比值趋于无穷，不需要也不能用比值判断，直接放行。

    if speed_first > speed_second:
        answer = OPTIONS_HALF[0]
        winner_seg = seg_first
    else:
        answer = OPTIONS_HALF[1]
        winner_seg = seg_second

    # ── v7 新增：核对其余候选关节是否在"同一半段"也呈现明显更快，命中的
    # body part 一并计入 evidence——evidence 不再等于"问题问的那个关节对应
    # 的 part"这一固定映射，杜绝纯文本捷径 ──
    corroborating_parts: List[str] = []
    for other_desc, other_idx, other_part in _SPEED_JOINT_CANDIDATES:
        if other_part == part:
            continue
        other_res = _compute_half_speeds(joints_full, fps, s, mid, e, other_idx)
        if other_res is None:
            continue
        o_first, o_second = other_res
        o_lo, o_hi = sorted([o_first, o_second])
        if o_hi < 1e-8:
            continue
        if o_lo >= 1e-8 and (o_hi / o_lo) < CORROBORATION_RATIO_THRESHOLD:
            continue
        o_winner = OPTIONS_HALF[0] if o_first > o_second else OPTIONS_HALF[1]
        if o_winner == answer and other_part not in corroborating_parts:
            corroborating_parts.append(other_part)
    evidence_parts = [part] + corroborating_parts

    sample_id = f"{clip.clip_id}_{s}_temp_speed_{joint_desc.replace(' ', '_')}"
    tmpl = SPEED_HALF_QUESTION_TEMPLATES[
        _pick_template_variant(sample_id, len(SPEED_HALF_QUESTION_TEMPLATES))]
    question = tmpl.format(joint=joint_desc)

    ratio_str = f"{hi / lo:.2f}" if lo >= 1e-8 else "inf(one half essentially static)"

    evidence = [Evidence(
        kind=EvidenceKind.MOTION, parts=evidence_parts, source=EvidenceSource.AUTO_RELATION,
        frame_range=winner_seg.frame_range, time_range=winner_seg.time_range,
        # lo==0 时比值无界，用一个有界的哨兵分数（不写 inf，JSON 不支持）；
        # 真实的比值信息完整保留在 note 里，供人工核查时看真实数字。
        score=float(hi / lo) if lo >= 1e-8 else 999.0,
        note=f"{joint_desc} mean speed: first_half={speed_first:.4f} m/s, "
             f"second_half={speed_second:.4f} m/s, ratio={ratio_str}; "
             f"corroborating_parts={corroborating_parts}",
    )]

    # sensitivity CF：冻结获胜那一半里的目标关节（整个 body part，不是单个
    # 关节坐标——见文件头 v7 说明）→ 期望答案翻转到另一半
    other_answer = OPTIONS_HALF[1] if answer == OPTIONS_HALF[0] else OPTIONS_HALF[0]
    # invariance CF：v7 改用规则表，不再硬编码 left_leg（见文件头 v7 说明）
    invariance_target = SPEED_INVARIANCE_TARGET.get(part, "head")
    cfs = [
        Counterfactual(
            intervention=InterventionType.FREEZE_TO_INITIAL,
            role=CFRole.SENSITIVITY,
            expected_effect=ExpectedEffect.ANSWER_SHOULD_CHANGE,
            target_parts=[part],
            target_frame_range=winner_seg.frame_range,
            expected_answer=other_answer,
            validation=CFValidation.ASSUMED,
            description=(f"Freeze {part} during {answer} (its winning half): "
                         f"its speed there should collapse to ~0, so the other "
                         f"half should become the faster one."),
        ),
    ]
    if invariance_target not in evidence_parts:
        cfs.append(Counterfactual(
            intervention=InterventionType.FREEZE_TO_INITIAL,
            role=CFRole.INVARIANCE,
            expected_effect=ExpectedEffect.ANSWER_SHOULD_REMAIN,
            target_parts=[invariance_target],
            target_frame_range=winner_seg.frame_range,
            expected_answer=answer,
            validation=CFValidation.ASSUMED,
            description=(f"Freeze {invariance_target} (weakly coupled to {joint_desc} "
                         f"movement, see SPEED_INVARIANCE_TARGET) during {answer}: "
                         f"the speed comparison outcome should not change."),
        ))

    return QASample(
        sample_id=sample_id,
        clip=clip, segments=[seg_first, seg_second], split=split,
        qa=QAPair(
            qa_type=QAType.TEMPORAL,
            question=question,
            question_template=tmpl,
            question_source=QuestionSource.TEMPLATE,
            answer=answer, answer_type=AnswerType.MULTIPLE_CHOICE,
            options=list(OPTIONS_HALF),
            evidence=evidence, counterfactuals=cfs))


def gen_temporal_speed_half_qa(
    joints_full: np.ndarray, fps: float,
    clip: MotionClip, seg: MotionSegment, split: str,
) -> List[QASample]:
    out = []
    for joint_desc, joint_idx, part in _SPEED_JOINT_CANDIDATES:
        smp = _gen_speed_half_for_joint(
            joints_full, fps, clip, seg, joint_desc, joint_idx, part, split)
        if smp is not None:
            out.append(smp)
    return out


# ===========================================================================
# 子类型 2：extremum_half —— 某个量的全局极值（最高/最低点）落在前半段还是后半段
# ===========================================================================
def _gen_extremum_half_for_joint(
    joints_full: np.ndarray, up_axis: int,
    clip: MotionClip, seg: MotionSegment,
    measure_desc: str, joint_idx: int, part: str,
    extremum_kind: str,   # "max" or "min"
    split: str,
) -> Optional[QASample]:
    s, e = seg.frame_range
    if e - s < MIN_SEG_FRAMES_TEMPORAL:
        return None

    series = joints_full[s:e, joint_idx, up_axis]   # (L,)
    L = len(series)
    mid_local = L // 2

    rng = float(series.max() - series.min())
    if rng < HEIGHT_EXTREMUM_MIN_RANGE_M:
        return None   # 整个片段这个量几乎不变，没有有意义的"极值时机"可问

    idx = _local_extremum_idx(series, extremum_kind)
    if abs(idx - mid_local) < HEIGHT_EXTREMUM_MARGIN_FRAMES:
        return None   # 极值点太靠近中点，前/后半段不好界定，跳过（避免擦边样本）

    seg_first, seg_second, mid = _split_segment_half(seg, clip.clip_id, 1.0)
    answer = OPTIONS_HALF[0] if idx < mid_local else OPTIONS_HALF[1]
    # v7 修订：提前算出"极值所在的那半段"，evidence 和下面的 sensitivity CF
    # 统一从这一个变量取 frame_range/time_range，避免两处各自计算出不一致的窗口
    winner_half_seg = seg_first if answer == OPTIONS_HALF[0] else seg_second

    # ── v7 新增：核对联证候选部位是否在附近也出现同种极值，命中就计入 evidence ──
    corr_parts: List[str] = []
    for corr_part, corr_joint in _EXTREMUM_CORR_CANDIDATES.get(part, []):
        corr_series = joints_full[s:e, corr_joint, up_axis]
        if len(corr_series) != L:
            continue
        corr_idx = _local_extremum_idx(corr_series, extremum_kind)
        if abs(corr_idx - idx) <= EXTREMUM_CORR_WINDOW_FRAMES:
            corr_parts.append(corr_part)
    evidence_parts = [part] + corr_parts

    templates = (EXTREMUM_MAX_QUESTION_TEMPLATES if extremum_kind == "max"
                 else EXTREMUM_MIN_QUESTION_TEMPLATES)
    sample_id = (f"{clip.clip_id}_{s}_temp_ext{extremum_kind}_"
                 f"{measure_desc.replace(' ', '_')}")
    tmpl = templates[_pick_template_variant(sample_id, len(templates))]
    question = tmpl.format(measure=measure_desc)

    # v7 修订：frame_range 从整段 (s, e) 收窄为 winner_half_seg（极值真正所在
    # 的那半段），理由与 speed_half 一致——见 speed_half 里的注释
    evidence = [Evidence(
        kind=EvidenceKind.MOTION, parts=evidence_parts, source=EvidenceSource.AUTO_RELATION,
        frame_range=winner_half_seg.frame_range, time_range=winner_half_seg.time_range,
        score=rng,
        note=f"{measure_desc} {extremum_kind} at local frame {idx}/{L} "
             f"(mid={mid_local}), range={rng:.4f} m; corroborating_parts={corr_parts}",
    )]

    other_answer = OPTIONS_HALF[1] if answer == OPTIONS_HALF[0] else OPTIONS_HALF[0]
    cfs: List[Counterfactual] = []

    freeze_range = winner_half_seg.frame_range
    freeze_start_local = 0 if answer == OPTIONS_HALF[0] else mid_local
    freeze_start_value = float(series[freeze_start_local])
    other_half_series = series[mid_local:] if answer == OPTIONS_HALF[0] else series[:mid_local]
    if len(other_half_series) > 0:
        other_half_extreme = (float(other_half_series.max()) if extremum_kind == "max"
                               else float(other_half_series.min()))
        # 边界保护：冻结起始值本身已经比另一半的极值还极端时，冻结后极值不会
        # 真的转移到另一半，这条 CF 的 expected_answer 预测不可靠，直接跳过。
        boundary_safe = (
            freeze_start_value < other_half_extreme if extremum_kind == "max"
            else freeze_start_value > other_half_extreme
        )
        if boundary_safe:
            cfs.append(Counterfactual(
                intervention=InterventionType.FREEZE_TO_INITIAL,
                role=CFRole.SENSITIVITY,
                expected_effect=ExpectedEffect.ANSWER_SHOULD_CHANGE,
                target_parts=[part],
                target_frame_range=freeze_range,
                expected_answer=other_answer,
                validation=CFValidation.ASSUMED,
                description=(f"Freeze {part} during {answer} (the half containing the "
                             f"{extremum_kind}): that half's {measure_desc} becomes flat "
                             f"at its starting value ({freeze_start_value:.4f} m), which is "
                             f"less extreme than the other half's own {extremum_kind} "
                             f"({other_half_extreme:.4f} m), so the global {extremum_kind} "
                             f"should shift to the other half."),
            ))

    invariance_target = EXTREMUM_INVARIANCE_TARGET.get(part)
    if invariance_target and invariance_target not in evidence_parts:
        cfs.append(Counterfactual(
            intervention=InterventionType.FREEZE_TO_INITIAL,
            role=CFRole.INVARIANCE,
            expected_effect=ExpectedEffect.ANSWER_SHOULD_REMAIN,
            target_parts=[invariance_target],
            target_frame_range=freeze_range,
            expected_answer=answer,
            validation=CFValidation.ASSUMED,
            description=(f"Freeze {invariance_target} (weakly coupled to {measure_desc}, "
                         f"see EXTREMUM_INVARIANCE_TARGET) during {answer}: the "
                         f"{extremum_kind} location should not change."),
        ))

    return QASample(
        sample_id=sample_id,
        clip=clip, segments=[seg_first, seg_second], split=split,
        qa=QAPair(
            qa_type=QAType.TEMPORAL,
            question=question,
            question_template=tmpl,
            question_source=QuestionSource.TEMPLATE,
            answer=answer, answer_type=AnswerType.MULTIPLE_CHOICE,
            options=list(OPTIONS_HALF),
            evidence=evidence, counterfactuals=cfs))


def gen_temporal_extremum_half_qa(
    joints_full: np.ndarray, up_axis: int,
    clip: MotionClip, seg: MotionSegment, split: str,
) -> List[QASample]:
    out = []
    for measure_desc, joint_idx, part in _HEIGHT_JOINT_CANDIDATES:
        for kind in ("max", "min"):
            smp = _gen_extremum_half_for_joint(
                joints_full, up_axis, clip, seg, measure_desc, joint_idx, part,
                kind, split)
            if smp is not None:
                out.append(smp)
    return out


# ===========================================================================
# 跨候选池的确定性采样限流
# ===========================================================================
def _sample_temporal_candidates(
    candidates: List[QASample], clip_id: str, seg_start: int,
    k: int = MAX_TEMPORAL_PER_SEGMENT,
) -> List[QASample]:
    """
    对同一 segment 生成的全部 temporal 候选（speed_half + extremum_half）
    做确定性无放回抽样，最多保留 k 条。

    确定性来自 MD5(clip_id + seg_start) 作为随机种子——同一份数据每次重新
    生成时，同一个 segment 抽到的样本完全一致，可复现；不同 segment 之间
    种子不同，抽样结果不会系统性偏向某一种候选类型。
    """
    if len(candidates) <= k:
        return candidates
    # 先按 sample_id 排序，确保候选顺序本身是确定的（不依赖生成时的字典/循环顺序）
    ordered = sorted(candidates, key=lambda smp: smp.sample_id)
    seed = int(hashlib.md5(f"{clip_id}_{seg_start}_pick".encode()).hexdigest(), 16)
    rng = random.Random(seed)
    idxs = list(range(len(ordered)))
    rng.shuffle(idxs)
    chosen = sorted(idxs[:k])   # 保持抽中样本原有的相对顺序
    return [ordered[i] for i in chosen]



def gen_temporal_qa_kinematic(
    joints_full: np.ndarray, up_axis: int, up_axis_conf: float, fps: float,
    clip: MotionClip, seg: MotionSegment, split: str,
) -> List[QASample]:
    candidates: List[QASample] = []
    candidates += gen_temporal_speed_half_qa(joints_full, fps, clip, seg, split)
    if up_axis_conf >= 1.5:   # extremum_half 依赖 up_axis，与 motion_attribute 的门槛一致
        candidates += gen_temporal_extremum_half_qa(joints_full, up_axis, clip, seg, split)
    s, _ = seg.frame_range
    return _sample_temporal_candidates(candidates, clip.clip_id, s)
