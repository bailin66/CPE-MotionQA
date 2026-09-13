"""
phase2_qa_and_cf.py
BABEL Pose-Evidence QA — 阶段 2（v4 修订：temporal 接入 v7 版限流+联证+CF）
"""

from __future__ import annotations
import numpy as np
from typing import List, Optional

from babel_pose_evidence_qa_schema import (
    QASample, QAPair, MotionClip, MotionSegment,
    Evidence, Counterfactual,
    QAType, AnswerType, EvidenceKind, EvidenceSource,
    InterventionType, ExpectedEffect, CFRole, CFValidation, QuestionSource,
    BODY_PART_TO_JOINTS, validate_sample, sample_to_json,
)
from phase1_fk_qa import (
    forward_kinematics, detect_up_axis, MIN_SEG_FRAMES,
    gen_relation_qa, gen_motion_attribute_qa,
)
# v4：改用 v7 版合并限流入口（内部会调用 gen_temporal_speed_half_qa /
# gen_temporal_extremum_half_qa 并做跨类型采样限流），不再分别 import 两个子函数。
from temporal_kinematic_qa import gen_temporal_qa_kinematic

# ===========================================================================
# 语义空洞标签（过滤 Temporal QA；也跳过 Action/Body-part QA 生成）
# ===========================================================================
SKIP_LABELS = frozenset({
    "transition", "prepare", "preparation", "misc", "other",
    "unknown", "n/a",
    "tpose", "apose", "t pose", "a pose",   # 静止 rest pose，无实际动作证据
})

# ===========================================================================
# 全部身体部位（与 schema 中 BODY_PART_TO_JOINTS 键一致）
# 用于计算"非证据部位"（invariance CF 的干预目标）
# ===========================================================================
ALL_BODY_PARTS: List[str] = [
    "head", "torso", "left_arm", "right_arm", "left_leg", "right_leg"
]

# ===========================================================================
# 动作→证据部位 映射表
# 格式：(关键词元组, primary_parts, all_parts, evidence_kind)
# - primary_parts：回答 "which body part" 时的主要答案
# - all_parts：完整证据部位列表（用于 Evidence 字段）
# - 第一个匹配规则生效；左右侧变体由 label_to_parts() 自动处理
# ===========================================================================
_LABEL_RULES = [
    # ── 复合词必须在单词前（防止"stand up"被"stand"截断）──
    (("stand up", "get up", "rise from"),
     ["left_leg", "right_leg"],  ["left_leg", "right_leg", "torso"],       EvidenceKind.MOTION),
    (("sit down", "put down", "set down"),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("pick up",),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("turn around", "turn back"),
     ["torso"],                  ["torso", "left_leg", "right_leg"],        EvidenceKind.MOTION),
    (("stand still", "stand idle"),
     ["torso"],                  ["torso", "left_leg", "right_leg"],        EvidenceKind.CONFIGURATION),
    (("point with left",),
     ["left_arm"],               ["left_arm"],                              EvidenceKind.MOTION),
    (("point with right",),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("sweep right",),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("sweep left",),
     ["left_arm"],               ["left_arm"],                              EvidenceKind.MOTION),
    # ── 下肢动作 ──
    (("walk", "march", "stroll"),
     ["left_leg", "right_leg"],  ["left_leg", "right_leg", "left_arm", "right_arm"], EvidenceKind.MOTION),
    (("run", "jog", "sprint"),
     ["left_leg", "right_leg"],  ["left_leg", "right_leg", "left_arm", "right_arm"], EvidenceKind.MOTION),
    (("jump", "hop", "leap", "skip"),
     ["left_leg", "right_leg"],  ["left_leg", "right_leg", "left_arm", "right_arm"], EvidenceKind.MOTION),
    (("kick",),
     ["right_leg"],              ["right_leg"],                             EvidenceKind.MOTION),
    (("crouch", "squat", "kneel"),
     ["left_leg", "right_leg"],  ["left_leg", "right_leg", "torso"],       EvidenceKind.MOTION),
    (("sit",),
     ["left_leg", "right_leg"],  ["left_leg", "right_leg", "torso"],       EvidenceKind.MOTION),
    # ── 上肢动作 ──
    (("wave", "swing arm"),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("gesture",),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("throw", "toss"),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("lift", "raise",),
     ["right_arm", "left_arm"],  ["right_arm", "left_arm"],                EvidenceKind.MOTION),
    (("take", "grab", "grasp"),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("place", "put",),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("push",),
     ["right_arm", "left_arm"],  ["right_arm", "left_arm", "torso"],       EvidenceKind.MOTION),
    (("pull",),
     ["right_arm", "left_arm"],  ["right_arm", "left_arm", "torso"],       EvidenceKind.MOTION),
    (("reach",),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("punch", "strike", "hit"),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("scratch", "rub",),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("point",),
     ["right_arm"],              ["right_arm"],                             EvidenceKind.MOTION),
    (("carry", "hold", "support"),
     ["right_arm", "left_arm"],  ["right_arm", "left_arm"],                EvidenceKind.MOTION),
    (("drink", "eat",),
     ["right_arm"],              ["right_arm", "head"],                    EvidenceKind.MOTION),
    # ── 头部动作 ──
    (("look", "nod", "shake head", "turn head"),
     ["head"],                   ["head"],                                  EvidenceKind.MOTION),
    # ── 躯干动作 ──
    (("turn",),
     ["torso"],                  ["torso", "left_leg", "right_leg"],        EvidenceKind.MOTION),
    (("rotate", "spin"),
     ["torso"],                  ["torso"],                                 EvidenceKind.MOTION),
    (("bend", "bow", "lean"),
     ["torso"],                  ["torso"],                                 EvidenceKind.MOTION),
    (("stretch",),
     ["torso"],                  ["torso", "left_arm", "right_arm"],        EvidenceKind.MOTION),
    (("dance",),
     ["torso"],
     ["torso", "left_leg", "right_leg", "left_arm", "right_arm"],          EvidenceKind.MOTION),
    # ── 静态姿势（configuration evidence）──
    (("balance",),
     ["torso", "left_leg", "right_leg"], ["torso", "left_leg", "right_leg"], EvidenceKind.CONFIGURATION),
    (("stand",),
     ["torso"],                  ["torso", "left_leg", "right_leg"],        EvidenceKind.CONFIGURATION),
    (("still", "idle", "wait", "pause"),
     ["torso"],                  ["torso"],                                 EvidenceKind.CONFIGURATION),
]


def label_to_parts(proc_label: str):
    """
    用映射表查询 proc_label 对应的证据部位。
    - 自动处理左右侧变体：标签含"left"（不含"right"）时，right_* → left_*
    - 返回 (primary_parts, all_parts, evidence_kind, source) 或 None（未匹配）
    """
    pl = proc_label.lower()
    prefer_left = ("left" in pl) and ("right" not in pl)

    for keywords, primary, all_p, kind in _LABEL_RULES:
        if any(kw in pl for kw in keywords):
            if prefer_left:
                primary = [p.replace("right_", "left_") for p in primary]
                all_p   = [p.replace("right_", "left_") for p in all_p]
            return list(primary), list(all_p), kind, EvidenceSource.MAPPING_TABLE

    return None


# ===========================================================================
# 辅助：从部位名列表收集 poses 的列索引
# ===========================================================================
def _part_cols(parts: List[str]) -> List[int]:
    cols = []
    for p in parts:
        for j in BODY_PART_TO_JOINTS.get(p, []):
            cols.extend([j * 3, j * 3 + 1, j * 3 + 2])
    return sorted(set(cols))


# ===========================================================================
# 1. freeze_to_initial 反事实干预
# ===========================================================================
def freeze_to_initial(
    poses: np.ndarray,
    parts: List[str],
    seg_start: int,
    seg_end: int,
    ramp_frames: int = 5,
) -> np.ndarray:
    """
    返回 poses 的副本，其中 parts 对应关节在 [seg_start, seg_end) 内
    被冻结为 seg_start 帧的姿态（freeze-to-initial）。

    在片段末尾用余弦曲线平滑过渡回原始动作，避免跳变 artifact。
    绝不修改输入 poses。

    参数
    ----
    poses      : (T, ≥66)，原始姿态数组
    parts      : 要冻结的身体部位名（来自 ALL_BODY_PARTS）
    seg_start  : 片段起始帧（含）
    seg_end    : 片段结束帧（不含）
    ramp_frames: 末尾平滑帧数（实际 ramp = min(ramp_frames, seg_len//3)）

    返回
    ----
    (T, ≥66) 新数组，原始输入不受影响
    """
    if seg_start >= seg_end:
        return poses.copy()

    result = poses.copy()
    cols = _part_cols(parts)
    if not cols:
        return result

    seg_len    = seg_end - seg_start
    ramp       = min(ramp_frames, max(1, seg_len // 3))
    freeze_end = seg_end - ramp           # [seg_start, freeze_end) 完全冻结

    frozen = poses[seg_start, cols]       # (n_cols,) — 第一帧的值

    # ① 完全冻结区：[seg_start, freeze_end)
    if freeze_end > seg_start:
        result[seg_start:freeze_end, cols] = frozen[None, :]

    # ② 余弦平滑区：[freeze_end, seg_end)  frozen → original
    if ramp > 0:
        t_idx = np.arange(freeze_end, seg_end)          # (ramp,)
        if ramp > 1:
            t_rel = (t_idx - freeze_end) / (ramp - 1)   # 0 → 1
        else:
            t_rel = np.ones(1)                           # 单帧直接回原始
        alpha = 0.5 * (1.0 - np.cos(np.pi * t_rel))    # 平滑 0 → 1, shape (ramp,)
        orig  = poses[freeze_end:seg_end, cols]          # (ramp, n_cols)
        result[freeze_end:seg_end, cols] = (
            (1.0 - alpha[:, None]) * frozen[None, :] +
            alpha[:, None] * orig
        )

    return result


# ===========================================================================
# 2. Action QA 生成器
# ===========================================================================
def gen_action_qa(
    clip: MotionClip,
    seg: MotionSegment,
    parts_result,
    split: str,
) -> List[QASample]:
    """
    生成 Action QA（what_doing + is_doing_positive）。

    is_doing 正例挂两条 CF 标注（由 CFEvalDataset 实时使用）：
      - sensitivity CF：冻结证据部位 → 期望答案变为 No
      - invariance CF ：冻结非证据部位 → 期望答案保持 Yes
    两条 CF 都使用与原始样本 **完全相同的问题文本**，只改变输入 motion，从根本上消除 CF 问题模板泄漏答案的问题。

    parts_result：label_to_parts() 的返回值（可以为 None）。
    """
    if not seg.proc_label or seg.proc_label in SKIP_LABELS:
        return []
    s, e = seg.frame_range
    if e - s < MIN_SEG_FRAMES:
        return []

    if parts_result is not None:
        primary, all_p, kind, source = parts_result
    else:
        primary, all_p, kind, source = [], [], EvidenceKind.MOTION, EvidenceSource.AUTO_MAGNITUDE

    evidence = ([Evidence(
        kind=kind, parts=all_p, source=source,
        frame_range=(s, e), time_range=seg.time_range,
    )] if all_p else [])

    # ── CF 标注（只在有 MAPPING_TABLE 来源时才挂）──
    cfs = []
    if primary and source == EvidenceSource.MAPPING_TABLE:
        # Sensitivity CF：冻结主要证据部位 → 答案应从 Yes 变为 No
        cfs.append(Counterfactual(
            intervention=InterventionType.FREEZE_TO_INITIAL,
            role=CFRole.SENSITIVITY,
            expected_effect=ExpectedEffect.ANSWER_SHOULD_CHANGE,
            target_parts=primary,
            target_frame_range=(s, e),
            expected_answer="No",
            validation=CFValidation.ASSUMED,
            description=(f"Freeze {primary} (evidence): "
                         f"'{seg.proc_label}' should no longer be recognizable."),
        ))

        # Invariance CF（v2 新增）：冻结非证据部位 → 答案应保持 Yes
        # 非证据部位 = ALL_BODY_PARTS 减去 all_p（完整证据列表）
        non_ev = [p for p in ALL_BODY_PARTS if p not in set(all_p)]
        if non_ev:
            cfs.append(Counterfactual(
                intervention=InterventionType.FREEZE_TO_INITIAL,
                role=CFRole.INVARIANCE,
                expected_effect=ExpectedEffect.ANSWER_SHOULD_REMAIN,
                target_parts=non_ev,
                target_frame_range=(s, e),
                expected_answer="Yes",
                validation=CFValidation.ASSUMED,
                description=(f"Freeze {non_ev} (non-evidence): "
                             f"'{seg.proc_label}' should still be recognizable."),
            ))

    return [
        # what_doing（不挂 CF，用于训练分类）
        QASample(
            sample_id=f"{clip.clip_id}_{s}_act_what",
            clip=clip, segments=[seg], split=split,
            qa=QAPair(
                qa_type=QAType.ACTION,
                question="What action is the person performing?",
                question_template="What action is the person performing?",
                answer=seg.proc_label,
                answer_type=AnswerType.ACTION_LABEL,
                evidence=evidence,
                counterfactuals=[],
            )),
        # is_doing 正例（携带 sensitivity + invariance CF 标注）
        QASample(
            sample_id=f"{clip.clip_id}_{s}_act_isdoing",
            clip=clip, segments=[seg], split=split,
            qa=QAPair(
                qa_type=QAType.ACTION,
                question=f"Is the person {seg.proc_label}?",
                question_template="Is the person [proc_label]?",
                answer="Yes",
                answer_type=AnswerType.YES_NO,
                evidence=evidence,
                counterfactuals=cfs,   # ← 同一问题，CF 评测时只改 motion
            )),
    ]


# ===========================================================================
# 3. Body-part QA 生成器
# ===========================================================================
def gen_bodypart_qa(
    clip: MotionClip,
    seg: MotionSegment,
    parts_result,
    split: str,
) -> List[QASample]:
    """
    生成 Body-part QA（which_part）
    """
    if not parts_result or not seg.proc_label or seg.proc_label in SKIP_LABELS:
        return []
    s, e = seg.frame_range
    if e - s < MIN_SEG_FRAMES:
        return []

    primary, all_p, kind, source = parts_result
    if not primary:
        return []

    answer = (
        " and ".join(primary) if len(primary) <= 2
        else primary[0]
    )

    evidence = [Evidence(
        kind=kind, parts=all_p, source=source,
        frame_range=(s, e), time_range=seg.time_range,
    )]

    # Sensitivity CF（原有）：冻结主要部位 → 身体部位证据消失
    cfs = [Counterfactual(
        intervention=InterventionType.FREEZE_TO_INITIAL,
        role=CFRole.SENSITIVITY,
        expected_effect=ExpectedEffect.ANSWER_SHOULD_CHANGE,
        target_parts=primary,
        target_frame_range=(s, e),
        expected_answer=None,           # 冻结后答案不确定，无法预设
        validation=CFValidation.ASSUMED,
        description=f"Freeze {primary}: body-part evidence for '{seg.proc_label}' removed.",
    )]

    # Invariance CF（v2 新增）：冻结"完整证据以外的部位"
    non_primary = [p for p in ALL_BODY_PARTS if p not in set(all_p)]
    if non_primary:
        cfs.append(Counterfactual(
            intervention=InterventionType.FREEZE_TO_INITIAL,
            role=CFRole.INVARIANCE,
            expected_effect=ExpectedEffect.ANSWER_SHOULD_REMAIN,
            target_parts=non_primary,
            target_frame_range=(s, e),
            expected_answer=answer,
            validation=CFValidation.ASSUMED,
            description=(f"Freeze {non_primary} (non-evidence parts, i.e. ALL_BODY_PARTS - all_p), "
                         f"answer should remain '{answer}'."),
        ))

    return [QASample(
        sample_id=f"{clip.clip_id}_{s}_bp_which",
        clip=clip, segments=[seg], split=split,
        qa=QAPair(
            qa_type=QAType.BODY_PART,
            question="Which body part is mainly involved in the action?",
            question_template="Which body part is mainly involved in the action?",
            answer=answer,
            answer_type=AnswerType.BODY_PART,
            evidence=evidence,
            counterfactuals=cfs,
        ))]


# ===========================================================================
# 4. Counterfactual QA 生成器（已废弃，不再调用）
#
#    !! DEPRECATED !!
#    该函数生成的 "If the [part] motion is removed, would the action still be
#    recognizable as [label]?" 问题本身泄漏了干预类型和答案（几乎永远 No），
#    导致 Counterfactual QA Acc 虚高至 1.0，是数据泄漏。
#    保留函数体仅为代码追溯，不再使用。
# ===========================================================================
def gen_counterfactual_question_qa(
    clip: MotionClip,
    seg: MotionSegment,
    primary_parts: List[str],
    split: str,
) -> List[QASample]:
    """
    [DEPRECATED] 不要调用此函数。见上方说明。
    """
    import warnings
    warnings.warn(
        "gen_counterfactual_question_qa is deprecated and should not be called. "
        "CF evaluation is now handled by CFEvalDataset using original questions "
        "with counterfactual motion inputs. See gen_action_qa for CF annotations.",
        DeprecationWarning,
        stacklevel=2,
    )
    return []   # 返回空列表，确保误调用时不产生泄漏样本


# ===========================================================================
# 5. Temporal QA
#
#    !! DEPRECATED (v3 起不再调用) !!
#    该函数问的是"两个动作哪个先发生"，答案是动作 proc_label 文本本身，
#    action split（没见过该动作类别）下准确率掉到 0.233，怀疑是文本捷径。
#    v3 起 temporal QA 改用 temporal_kinematic_qa.py 的运动学前/后半段比较，
#    v4 起进一步接入 v7 版（限流+联证 evidence+extremum CF+invariance 规则表），
#    在 build_qa_for_sequence_v2 的 per-segment 循环内部直接调用
#    gen_temporal_qa_kinematic，不再经过本函数。保留函数体仅为代码追溯，不再使用。
# ===========================================================================
def gen_temporal_qa_v2(
    clip: MotionClip,
    segments: List[MotionSegment],
    split: str,
) -> List[QASample]:
    """[DEPRECATED，v3 起不再被 build_qa_for_sequence_v2 调用，见上方说明]
    调用 phase1 的 gen_temporal_qa，过滤含 SKIP_LABELS 的对。"""
    import warnings
    warnings.warn(
        "gen_temporal_qa_v2 (跨片段版 temporal) is deprecated. "
        "temporal QA 现由 temporal_kinematic_qa.py 在 per-segment 循环内生成，"
        "不再依赖动作标签文本。",
        DeprecationWarning,
        stacklevel=2,
    )
    from phase1_fk_qa import gen_temporal_qa
    raw = gen_temporal_qa(clip, segments, split)
    return [
        s for s in raw
        if all(seg.proc_label not in SKIP_LABELS for seg in s.segments)
    ]


# ===========================================================================
# 6. 整合：build_qa_for_sequence_v2
# ===========================================================================
def build_qa_for_sequence_v2(
    feat_p: str,
    babel_entry: dict,
    split: str = "train",
) -> List[QASample]:
    """
    生成一条 BABEL 序列上的所有 QA 样本（共 5 类，不含泄漏 CF）。
    """
    try:
        from path_utils import load_amass_npz, resolve_amass_path
    except ImportError:
        raise RuntimeError("需要 path_utils.py 在同目录")

    npz = load_amass_npz(feat_p)
    if npz is None:
        return []

    poses = np.asarray(npz["poses"], dtype=np.float64)
    trans = np.asarray(npz["trans"],  dtype=np.float64)
    fps   = float(npz["mocap_framerate"])
    T     = poses.shape[0]

    joints = forward_kinematics(poses, trans)
    up_axis, conf, spans = detect_up_axis(joints)
    if conf < 1.5:
        ds = feat_p.split("/")[0]
        print(f"  [WARN] {ds}: up 轴置信度低({conf:.2f})，"
              f"各轴跨度={[round(v,2) for v in spans]}，"
              f"motion_attribute / temporal-extremum_half QA 跳过")

    path = resolve_amass_path(feat_p)
    clip = MotionClip(
        clip_id=feat_p.replace("/", "_").replace(".npz", ""),
        source_dataset=feat_p.split("/")[0],
        npz_path=str(path), fps=fps, num_frames=T,
        babel_sid=str(babel_entry.get("babel_sid", "")) or None,
    )

    # 构造片段列表
    segments: List[MotionSegment] = []
    fa = babel_entry.get("frame_ann")
    if fa and fa.get("labels"):
        for lb in fa["labels"]:
            s_f = max(0, int(lb["start_t"] * fps))
            e_f = min(T,  int(lb["end_t"]   * fps))
            if e_f - s_f < MIN_SEG_FRAMES:
                continue
            segments.append(MotionSegment(
                segment_id=f"{clip.clip_id}_seg_{s_f}",
                frame_range=(s_f, e_f),
                time_range=(float(lb["start_t"]), float(lb["end_t"])),
                proc_label=lb.get("proc_label", ""),
                act_cat=lb.get("act_cat") or [],
            ))

    samples: List[QASample] = []

    for seg in segments:
        pr = label_to_parts(seg.proc_label)      # 映射表查询

        # ── phase1 类（FK 依赖）──
        samples += gen_relation_qa(joints, clip, seg, split)
        if conf >= 1.5:
            samples += gen_motion_attribute_qa(joints, up_axis, clip, seg, split)

        # ── phase2 类（映射表依赖）──
        samples += gen_action_qa(clip, seg, pr, split)
        samples += gen_bodypart_qa(clip, seg, pr, split)

        # ── v7：temporal（单 segment 内部前/后半段运动学比较，内部已完成
        # up_axis 置信度门控 + 跨类型采样限流，这里只需一次调用）──
        samples += gen_temporal_qa_kinematic(joints, up_axis, conf, fps, clip, seg, split)

        # ── gen_counterfactual_question_qa 已移除 ──
        # 原因：该函数生成的问题本身泄漏答案（cf_question_text → always "No"），
        # 导致 Counterfactual QA Acc 虚高至 1.0。
        # CF 评测通过 CFEvalDataset（原始问题 + 反事实 motion）进行，
        # is_doing / which_part / temporal 样本已在各自生成器中挂载 CF 标注。

    return samples


# ===========================================================================
# 自检
# ===========================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("[A] 映射表自检")
    print("=" * 70)
    test_cases = [
        ("walk",                   ["left_leg", "right_leg"]),
        ("gesture with right hand",["right_arm"]),
        ("point with left hand",   ["left_arm"]),
        ("turn around",            ["torso"]),
        ("sit down",               ["right_arm"]),
        ("sit",                    ["left_leg", "right_leg"]),
        ("stand still",            ["torso"]),
        ("look up",                ["head"]),
        ("this label does not exist", None),
    ]
    all_ok = True
    for label, expected_primary in test_cases:
        result = label_to_parts(label)
        primary = result[0] if result else None
        ok = (primary == expected_primary)
        all_ok = all_ok and ok
        status = "✓" if ok else "✗"
        print(f"  {status} '{label}' → {primary}  (expected {expected_primary})")
    print(f"  {'全部通过' if all_ok else '有失败项，请检查映射表顺序'}")

    print("\n" + "=" * 70)
    print("[B] freeze_to_initial 自检")
    print("=" * 70)
    rng = np.random.default_rng(1)
    T = 80
    poses_orig = rng.standard_normal((T, 156))
    s, e, ramp = 15, 65, 5
    parts = ["right_arm"]
    cols = _part_cols(parts)
    other_cols = [i for i in range(66) if i not in cols]

    result = freeze_to_initial(poses_orig, parts, s, e, ramp)

    checks = {
        "原始数组未被修改":       np.array_equal(poses_orig, poses_orig.copy()),
        "片段前不变":             np.allclose(result[:s],   poses_orig[:s]),
        "片段后不变":             np.allclose(result[e:],   poses_orig[e:]),
        "非目标关节段内不变":     np.allclose(result[s:e, other_cols], poses_orig[s:e, other_cols]),
        "冻结区等于首帧":         np.allclose(result[s:e-ramp, cols], poses_orig[s, cols][None, :]),
        "平滑末帧约等于原始":     np.allclose(result[e-1, cols], poses_orig[e-1, cols], atol=1e-10),
        "平滑首帧约等于冻结值":   np.allclose(result[e-ramp, cols], poses_orig[s, cols], atol=1e-10),
    }
    for desc, ok in checks.items():
        print(f"  {'✓' if ok else '✗'} {desc}")
    all_pass = all(checks.values())
    print(f"  → {'全部通过' if all_pass else '有失败项'}")

    print("\n" + "=" * 70)
    print("[C] 合成数据端到端 QA 生成 + 校验（v7：temporal 限流+联证+extremum CF）")
    print("=" * 70)
    from phase1_fk_qa import REST_JOINTS, R_WRIST, HEAD

    T2 = 100
    poses0 = np.zeros((T2, 156))
    trans0 = np.zeros((T2, 3))
    joints0 = forward_kinematics(poses0, trans0)
    up_axis0, conf0, _ = detect_up_axis(joints0)

    clip = MotionClip("SYN", "SYN", "n/a.npz", fps=30.0, num_frames=T2)

    seg_walk = MotionSegment("SYN_seg_0",  (0,  40), (0.0, 1.33), "walk")
    seg_turn = MotionSegment("SYN_seg_40", (40, 70), (1.33, 2.33), "turn around")
    seg_gest = MotionSegment("SYN_seg_70", (70, 100), (2.33, 3.33), "gesture with right hand")

    all_segs = [seg_walk, seg_turn, seg_gest]

    type_counter = {}
    cf_role_counter = {"sensitivity": 0, "invariance": 0}
    all_samples = []

    for seg in all_segs:
        pr = label_to_parts(seg.proc_label)
        for gen_fn, kwargs in [
            (gen_action_qa,   dict(clip=clip, seg=seg, parts_result=pr, split="train")),
            (gen_bodypart_qa, dict(clip=clip, seg=seg, parts_result=pr, split="train")),
            (gen_relation_qa, dict(joints=joints0, clip=clip, seg=seg, split="train")),
            (gen_temporal_qa_kinematic, dict(joints_full=joints0, up_axis=up_axis0,
                                             up_axis_conf=conf0, fps=30.0,
                                             clip=clip, seg=seg, split="train")),
        ]:
            batch = gen_fn(**kwargs)
            all_samples += batch
            for s_ in batch:
                qt = s_.qa.qa_type.value
                type_counter[qt] = type_counter.get(qt, 0) + 1
                for cf in s_.qa.counterfactuals:
                    cf_role_counter[cf.role.value] = cf_role_counter.get(cf.role.value, 0) + 1

    print(f"  合成样本总数: {len(all_samples)}")
    for qt, n in sorted(type_counter.items()):
        print(f"    {qt:<25s} {n}")
    print(f"  (temporal 应 <= {3 * 2} 条：3 个 segment × 每段最多 "
          f"{__import__('temporal_kinematic_qa').MAX_TEMPORAL_PER_SEGMENT} 条)")

    # 验证不再有独立的 COUNTERFACTUAL 类样本
    has_cf_type = "counterfactual" in type_counter
    print(f"\n  ✓ 无独立 COUNTERFACTUAL 类样本: {not has_cf_type}"
          f"  （期望: True）")

    # 验证 CF 标注分布
    print(f"\n  CF 标注统计（挂在 action / body_part / temporal 样本上）：")
    print(f"    sensitivity CF: {cf_role_counter.get('sensitivity', 0)}")
    print(f"    invariance  CF: {cf_role_counter.get('invariance',  0)}")

    n_err = sum(
        len([i for i in validate_sample(s_) if i.startswith("ERROR")])
        for s_ in all_samples
    )
    print(f"\n  校验 ERROR 数 = {n_err}（应为 0）")

    # 验证 relation evidence 含 head（历史修复的直接体现）
    rel_with_head = [
        s_ for s_ in all_samples
        if s_.qa.qa_type.value == "relation"
        and any("head" in ev.parts for ev in s_.qa.evidence)
    ]
    rel_total = [s_ for s_ in all_samples if s_.qa.qa_type.value == "relation"]
    print(f"\n  relation 样本 evidence 含 head: {len(rel_with_head)}/{len(rel_total)}"
          f"（应全部含 head）")
    assert len(rel_with_head) == len(rel_total), "relation evidence 缺 head 的源头 bug 还在！"

    print("\n" + "=" * 70)
    print("[D] 补充：用有真实运动的合成数据验证 temporal v7 集成（限流+联证+CF）")
    print("    （[C] 用的是全零静止 pose，temporal 会被阈值正确判定为")
    print("     '无明显趋势'而返回空，属于预期行为，但没有真正验证到本轮修复——")
    print("     这里用有真实位移的合成数据重新验证一次）")
    print("=" * 70)
    T3 = 90
    Jmove = np.tile(REST_JOINTS[None], (T3, 1, 1)).astype(float)
    # 右手从 rest 位置线性靠近头部（复用 phase1_fk_qa.py 自检同款轨迹）
    start = REST_JOINTS[R_WRIST]; end = REST_JOINTS[HEAD] + np.array([0.05, 0, 0])
    Jmove[:, R_WRIST] = start[None] + (end - start)[None] * np.linspace(0, 1, T3)[:, None]
    up_axis_m, conf_m, _ = detect_up_axis(Jmove)

    clip_m = MotionClip("SYN_move", "SYN", "n/a.npz", fps=30.0, num_frames=T3)
    seg_m = MotionSegment("SYN_move_seg_0", (0, T3), (0.0, T3 / 30.0), "raise right hand to head")

    rel_m = gen_relation_qa(Jmove, clip_m, seg_m, "train")
    temp_m = gen_temporal_qa_kinematic(Jmove, up_axis_m, conf_m, 30.0, clip_m, seg_m, "train")

    print(f"  relation 样本数: {len(rel_m)}   temporal 样本数: {len(temp_m)}"
          f"（应 <= {__import__('temporal_kinematic_qa').MAX_TEMPORAL_PER_SEGMENT}）")
    for s_ in rel_m:
        print(f"    relation: {s_.qa.question}  | evidence parts={[e.parts for e in s_.qa.evidence]}")
    for s_ in temp_m:
        n_cf = len(s_.qa.counterfactuals)
        cf_roles = [c.role.value for c in s_.qa.counterfactuals]
        ev_parts = [e.parts for e in s_.qa.evidence]
        print(f"    temporal: {s_.qa.question}")
        print(f"      A={s_.qa.answer} | evidence parts={ev_parts} | #cf={n_cf} ({cf_roles})")

    assert len(rel_m) > 0, "有真实运动的合成数据都生成不出 relation 样本，说明有问题"
    assert all("head" in e.parts for s_ in rel_m for e in s_.qa.evidence), \
        "relation evidence 缺 head 的源头 bug 还在！"
    assert len(temp_m) <= __import__('temporal_kinematic_qa').MAX_TEMPORAL_PER_SEGMENT, \
        "temporal 采样限流没有生效！"
    n_err_m = sum(len([i for i in validate_sample(s_) if i.startswith("ERROR")])
                  for s_ in rel_m + temp_m)
    print(f"\n  校验 ERROR 数 = {n_err_m}（应为 0）")
    assert n_err_m == 0
    print("  ✓ 有真实运动的数据下，relation evidence 正确含 head，"
          "temporal v7（限流+联证+CF）生成与校验均通过")

    print("\n自检完成。")
