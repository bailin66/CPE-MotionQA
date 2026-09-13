"""
BABEL Pose-Evidence QA  —  阶段 1：轻量近似 FK + QA 自动生成
==============================================================
"""

from __future__ import annotations
import hashlib
import numpy as np
from typing import List, Optional

from babel_pose_evidence_qa_schema import (
    QASample, QAPair, MotionClip, MotionSegment, Evidence, Counterfactual, Relation,
    QAType, AnswerType, EvidenceKind, EvidenceSource, RelationType,
    InterventionType, ExpectedEffect, CFRole, CFValidation, QuestionSource,
    BODY_PART_TO_JOINTS, validate_sample, sample_to_json,
)

# ===========================================================================
# SMPL 22 身体关节：父节点 + 近似 rest 骨架
# 关节顺序（与 BODY_PART_TO_JOINTS 一致）：
# 0 pelvis 1 l_hip 2 r_hip 3 spine1 4 l_knee 5 r_knee 6 spine2 7 l_ankle
# 8 r_ankle 9 spine3 10 l_foot 11 r_foot 12 neck 13 l_collar 14 r_collar
# 15 head 16 l_shoulder 17 r_shoulder 18 l_elbow 19 r_elbow 20 l_wrist 21 r_wrist
# ===========================================================================
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])

# 近似 SMPL neutral rest 关节绝对坐标（米，pelvis 在原点，y 向上，x 指向人物左侧）。
REST_JOINTS = np.array([
    [ 0.000,  0.000,  0.000],   # 0 pelvis
    [ 0.069, -0.086,  0.020],   # 1 l_hip
    [-0.069, -0.086,  0.020],   # 2 r_hip
    [-0.004,  0.097, -0.018],   # 3 spine1
    [ 0.105, -0.490,  0.010],   # 4 l_knee
    [-0.105, -0.490,  0.010],   # 5 r_knee
    [ 0.000,  0.234, -0.003],   # 6 spine2
    [ 0.090, -0.905, -0.020],   # 7 l_ankle
    [-0.090, -0.905, -0.020],   # 8 r_ankle
    [ 0.003,  0.285,  0.025],   # 9 spine3
    [ 0.115, -0.955,  0.105],   # 10 l_foot
    [-0.115, -0.955,  0.105],   # 11 r_foot
    [-0.013,  0.490,  0.000],   # 12 neck
    [ 0.075,  0.410,  0.010],   # 13 l_collar
    [-0.075,  0.410,  0.010],   # 14 r_collar
    [ 0.012,  0.610,  0.040],   # 15 head
    [ 0.180,  0.430,  0.000],   # 16 l_shoulder
    [-0.180,  0.430,  0.000],   # 17 r_shoulder
    [ 0.450,  0.420, -0.010],   # 18 l_elbow
    [-0.450,  0.420, -0.010],   # 19 r_elbow
    [ 0.710,  0.415, -0.010],   # 20 l_wrist
    [-0.710,  0.415, -0.010],   # 21 r_wrist
], dtype=np.float64)

# 每个关节相对父节点的 rest 偏移（FK 用）
OFFSETS = REST_JOINTS.copy()
OFFSETS[1:] = REST_JOINTS[1:] - REST_JOINTS[PARENTS[1:]]

# 常用关节索引
PELVIS, HEAD, NECK = 0, 15, 12
L_WRIST, R_WRIST = 20, 21
L_ANKLE, R_ANKLE = 7, 8
L_SHOULDER, R_SHOULDER = 16, 17

# 阈值（米）—— 可调
REL_APPROACH_M = 0.08    # 手-头距离变化超过此值才判 approach/recede
ATTR_UPDOWN_M  = 0.10    # 身体竖直位移超过此值才判 上/下
MIN_SEG_FRAMES = 6       # 片段太短不生成

# ===========================================================================
# 问法模板池 + 确定性挑选
# ===========================================================================

# relation：{side} 占位符，含义与旧版单一问法完全等价，只是措辞不同
RELATION_QUESTION_TEMPLATES: List[str] = [
    "Does the person's {side} hand move toward the head?",
    "Is the person's {side} hand approaching their head?",
    "Is the {side} hand getting closer to the head during this segment?",
]

# motion_attribute：无占位符（主语固定是"the person"整体）
MOTION_ATTRIBUTE_QUESTION_TEMPLATES: List[str] = [
    "Is the person's body moving upward or downward in this segment?",
    "Does the body rise or descend during this motion?",
    "Is the person's overall body position going up or down?",
]


TEMPORAL_QUESTION_TEMPLATES: List[str] = [
    "Which action happens first, {a} or {b}?",
    "Between {a} and {b}, which one occurs earlier?",
    "Of these two actions, {a} and {b}, which one comes first?",
]


def _pick_template_variant(key: str, n_variants: int) -> int:
    """
    根据 key（每条样本唯一、跨重跑稳定）确定性地从 n_variants 种问法模板里选一种。
    用 MD5 而不是 Python 内置 hash()：后者受 PYTHONHASHSEED 影响、不同进程/环境
    下不稳定，会导致每次重新生成数据时同一样本选到的问法都不一样，破坏可复现性。
    """
    if n_variants <= 1:
        return 0
    h = int(hashlib.md5(key.encode()).hexdigest(), 16)
    return h % n_variants


# ===========================================================================
# 轻量前向运动学
# ===========================================================================

def rodrigues_batch(rotvec: np.ndarray) -> np.ndarray:
    """轴角 (...,3) -> 旋转矩阵 (...,3,3)，向量化。"""
    shape = rotvec.shape[:-1]
    rv = rotvec.reshape(-1, 3)
    theta = np.linalg.norm(rv, axis=1, keepdims=True)        # (N,1)
    small = (theta < 1e-8).squeeze(-1)
    safe = np.where(theta < 1e-8, 1.0, theta)
    axis = rv / safe                                          # (N,3)
    ax, ay, az = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = np.zeros_like(ax)
    K = np.stack([zero, -az, ay, az, zero, -ax, -ay, ax, zero], axis=1).reshape(-1, 3, 3)
    s = np.sin(theta)[..., None]                              # (N,1,1)
    c = np.cos(theta)[..., None]
    I = np.eye(3)[None]
    R = I + s * K + (1.0 - c) * (K @ K)
    R[small] = np.eye(3)
    return R.reshape(*shape, 3, 3)


def forward_kinematics(poses: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """
    poses: (T,156) 或 (T,>=66)，取前 66 维 = 22 关节轴角
    trans: (T,3) 全局位移
    return: (T,22,3) 每帧关节世界坐标
    """
    T = poses.shape[0]
    rot = poses[:, :66].reshape(T, 22, 3)
    R = rodrigues_batch(rot)                                  # (T,22,3,3)
    G = np.empty((T, 22, 3, 3))
    J = np.empty((T, 22, 3))
    G[:, 0] = R[:, 0]
    J[:, 0] = trans                                           # pelvis 在原点 → 世界位置即 trans
    for j in range(1, 22):
        p = PARENTS[j]
        G[:, j] = np.matmul(G[:, p], R[:, j])
        J[:, j] = J[:, p] + np.einsum('tij,j->ti', G[:, p], OFFSETS[j])
    return J


# 身体中轴关节（头/脊柱/盆骨/脚踝）—— 用它们算竖直跨度，避免张开的手臂干扰
_AXIS_JOINTS = [HEAD, NECK, 9, 6, 3, PELVIS, L_ANKLE, R_ANKLE]


def detect_up_axis(joints: np.ndarray):
    """
    自动探测世界竖直轴：站立/运动的人，身体中轴'头-脚'方向跨度最大的轴即竖直轴。
    只用中轴关节（排除可横向张开的手臂），更稳健。
    return: (axis:int, confidence:float, ranges:list)。confidence = 最大跨度 / 次大跨度。
    """
    col = joints[:, _AXIS_JOINTS]
    spans = (col.max(axis=1) - col.min(axis=1)).mean(axis=0)   # 每轴平均跨度 (3,)
    order = np.argsort(spans)[::-1]
    axis = int(order[0])
    conf = float(spans[order[0]] / (spans[order[1]] + 1e-8))
    return axis, conf, spans.tolist()


def _trend(values: np.ndarray):
    """比较序列前 1/3 与后 1/3 的均值，返回 (delta=后-前, first_mean, last_mean)。"""
    n = len(values)
    k = max(1, n // 3)
    first = float(values[:k].mean())
    last = float(values[-k:].mean())
    return last - first, first, last


# ===========================================================================
# QA 生成器
# ===========================================================================

def gen_relation_qa(joints, clip: MotionClip, seg: MotionSegment, split: str) -> List[QASample]:
    """手是否靠近头：对左右手各生成一条（趋势不明显则跳过）。
    """
    s, e = seg.frame_range
    sub = joints[s:e]
    if len(sub) < MIN_SEG_FRAMES:
        return []
    out = []
    for side, wrist, part, opp_leg in [
        ("right", R_WRIST, "right_arm", "left_leg"),
        ("left",  L_WRIST, "left_arm",  "right_leg"),
    ]:
        d = np.linalg.norm(sub[:, wrist] - sub[:, HEAD], axis=1)
        delta, first, last = _trend(d)
        if delta < -REL_APPROACH_M:
            answer, rel = "Yes", RelationType.APPROACH
        elif delta > REL_APPROACH_M:
            answer, rel = "No", RelationType.RECEDE
        else:
            continue   # 趋势不清晰，跳过（避免噪声样本）

        evidence = [Evidence(
            kind=EvidenceKind.MOTION, parts=[part, "head"], source=EvidenceSource.AUTO_RELATION,
            frame_range=(s, e), time_range=seg.time_range,
            relation=Relation(part, "head", rel), score=abs(delta),
            note=f"dist {first:.3f}->{last:.3f} m",
        )]
        cfs = [Counterfactual(   # invariance：冻结无关腿 → 答案应不变
            intervention=InterventionType.FREEZE_TO_INITIAL, role=CFRole.INVARIANCE,
            expected_effect=ExpectedEffect.ANSWER_SHOULD_REMAIN,
            target_parts=[opp_leg], target_frame_range=(s, e),
            expected_answer=answer, validation=CFValidation.ASSUMED)]
        if answer == "Yes":      # sensitivity：冻结这只手 → 应不再靠近 → No
            cfs.insert(0, Counterfactual(
                intervention=InterventionType.FREEZE_TO_INITIAL, role=CFRole.SENSITIVITY,
                expected_effect=ExpectedEffect.ANSWER_SHOULD_CHANGE,
                target_parts=[part], target_frame_range=(s, e),
                expected_answer="No", validation=CFValidation.ASSUMED))

        sample_id = f"{clip.clip_id}_{s}_rel_{side}"
        tmpl = RELATION_QUESTION_TEMPLATES[
            _pick_template_variant(sample_id, len(RELATION_QUESTION_TEMPLATES))]

        out.append(QASample(
            sample_id=sample_id,
            clip=clip, segments=[seg], split=split,
            qa=QAPair(
                qa_type=QAType.RELATION,
                question=tmpl.format(side=side),
                question_template=tmpl,
                question_source=QuestionSource.TEMPLATE,
                answer=answer, answer_type=AnswerType.YES_NO,
                evidence=evidence, counterfactuals=cfs)))
    return out


def gen_motion_attribute_qa(joints, up_axis, clip, seg, split) -> List[QASample]:
    """身体整体上移/下移（用自动探测的竖直轴）。趋势不明显则跳过。
    """
    s, e = seg.frame_range
    sub = joints[s:e]
    if len(sub) < MIN_SEG_FRAMES:
        return []
    com = sub.mean(axis=1)[:, up_axis]            # 质心竖直分量
    delta, first, last = _trend(com)
    if abs(delta) < ATTR_UPDOWN_M:
        return []
    answer = "upward" if delta > 0 else "downward"
    evidence = [Evidence(
        kind=EvidenceKind.MOTION, parts=["torso", "left_leg", "right_leg"],
        source=EvidenceSource.AUTO_CONFIG, frame_range=(s, e), time_range=seg.time_range,
        score=abs(delta), note=f"vertical {first:.3f}->{last:.3f} m (up_axis={up_axis})")]
    cfs = [Counterfactual(  # invariance：冻结一只手不影响整体竖直移动
        intervention=InterventionType.FREEZE_TO_INITIAL, role=CFRole.INVARIANCE,
        expected_effect=ExpectedEffect.ANSWER_SHOULD_REMAIN,
        target_parts=["right_arm"], target_frame_range=(s, e),
        expected_answer=answer, validation=CFValidation.ASSUMED)]

    sample_id = f"{clip.clip_id}_{s}_attr_updown"
    tmpl = MOTION_ATTRIBUTE_QUESTION_TEMPLATES[
        _pick_template_variant(sample_id, len(MOTION_ATTRIBUTE_QUESTION_TEMPLATES))]

    return [QASample(
        sample_id=sample_id,
        clip=clip, segments=[seg], split=split,
        qa=QAPair(
            qa_type=QAType.MOTION_ATTRIBUTE,
            question=tmpl,
            question_template=tmpl,
            answer=answer, answer_type=AnswerType.MULTIPLE_CHOICE,
            options=["upward", "downward"],
            evidence=evidence, counterfactuals=cfs))]


def gen_temporal_qa(clip, segments: List[MotionSegment], split) -> List[QASample]:
    segs = sorted(segments, key=lambda x: x.time_range[0])
    out = []
    for i in range(len(segs) - 1):
        a, b = segs[i], segs[i + 1]
        if a.proc_label == b.proc_label:
            continue
        evidence = [Evidence(
            kind=EvidenceKind.MOTION, parts=[], source=EvidenceSource.AUTO_RELATION,
            frame_range=a.frame_range, time_range=a.time_range,
            note=f"'{a.proc_label}' starts at {a.time_range[0]:.2f}s before "
                 f"'{b.proc_label}' at {b.time_range[0]:.2f}s")]

        sample_id = f"{clip.clip_id}_temporal_{i}"
        tmpl = TEMPORAL_QUESTION_TEMPLATES[
            _pick_template_variant(sample_id, len(TEMPORAL_QUESTION_TEMPLATES))]

        out.append(QASample(
            sample_id=sample_id,
            clip=clip, segments=[a, b], split=split,
            qa=QAPair(
                qa_type=QAType.TEMPORAL,
                question=tmpl.format(a=a.proc_label, b=b.proc_label),
                question_template=tmpl,
                answer=a.proc_label, answer_type=AnswerType.MULTIPLE_CHOICE,
                options=[a.proc_label, b.proc_label], evidence=evidence)))
    return out


# ===========================================================================
# 在真实数据上的编排（用你的 path_utils；没有真实数据时不会被调用）
# ===========================================================================

def build_qa_for_sequence(feat_p: str, babel_entry: dict, split: str = "train") -> List[QASample]:
    """
    feat_p:      BABEL 里的 AMASS 相对路径
    babel_entry: train.json[sid] 那一条（含 feat_p / dur / frame_ann ...）
    返回该序列上生成的所有 QASample。
    """
    try:
        from path_utils import load_amass_npz, resolve_amass_path
    except ImportError:
        raise RuntimeError("需要 path_utils.py 在同目录（用于按 feat_p 定位 AMASS 文件）")

    npz = load_amass_npz(feat_p)
    if npz is None:
        return []
    poses = np.asarray(npz["poses"], dtype=np.float64)
    trans = np.asarray(npz["trans"], dtype=np.float64)
    fps = float(npz["mocap_framerate"])
    T = poses.shape[0]

    joints = forward_kinematics(poses, trans)
    up_axis, conf, spans = detect_up_axis(joints)
    if conf < 1.5:
        print(f"  [WARN] {feat_p}: up 轴探测置信度低({conf:.2f})，"
              f"各轴跨度={[round(s,2) for s in spans]}，建议人工核对（可能是躺卧类动作）")

    path = resolve_amass_path(feat_p)
    clip = MotionClip(
        clip_id=feat_p.replace("/", "_").replace(".npz", ""),
        source_dataset=feat_p.split("/")[0],
        npz_path=str(path), fps=fps, num_frames=T,
        babel_sid=str(babel_entry.get("babel_sid", "")) or None)

    # 构造 segments（来自 frame_ann）
    segments = []
    fa = babel_entry.get("frame_ann")
    if fa and fa.get("labels"):
        for k, lb in enumerate(fa["labels"]):
            s_f = max(0, int(lb["start_t"] * fps))
            e_f = min(T, int(lb["end_t"] * fps))
            if e_f - s_f < MIN_SEG_FRAMES:
                continue
            segments.append(MotionSegment(
                segment_id=f"{clip.clip_id}_seg_{s_f}",
                frame_range=(s_f, e_f),
                time_range=(float(lb["start_t"]), float(lb["end_t"])),
                proc_label=lb.get("proc_label", ""),
                act_cat=lb.get("act_cat", []) or []))

    samples: List[QASample] = []
    for seg in segments:
        samples += gen_relation_qa(joints, clip, seg, split)
        samples += gen_motion_attribute_qa(joints, up_axis, clip, seg, split)
    samples += gen_temporal_qa(clip, segments, split)
    return samples


# ===========================================================================
# 合成数据自检（无需真实 AMASS）
# ===========================================================================

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    print("=" * 70)
    print("[1] FK 正确性自检")
    print("=" * 70)
    T = 50
    poses0 = np.zeros((T, 156))
    trans = np.zeros((T, 3)); trans[:, 0] = np.linspace(0, 1, T)  # 沿 x 平移
    J = forward_kinematics(poses0, trans)
    # 零姿态 → 关节应等于 rest + trans
    expect = REST_JOINTS[None] + trans[:, None, :]
    print(f"  零姿态复现 rest 骨架: 最大误差 {np.abs(J - expect).max():.2e} (应≈0)")
    # 根节点绕 y(竖直) 旋转 90°：右手 x,z 应互换式旋转，pelvis 不动
    posesR = np.zeros((T, 156)); posesR[:, 1] = np.pi / 2   # 轴角 (0, pi/2, 0) = 绕 y 转 90°
    JR = forward_kinematics(posesR, np.zeros((T, 3)))
    print(f"  pelvis 旋转后仍在原点: {np.allclose(JR[:, PELVIS], 0)}")
    print(f"  右手 rest=({REST_JOINTS[R_WRIST]}) → 绕y90°后=({JR[0, R_WRIST].round(3)})")

    print("\n" + "=" * 70)
    print("[2] up 轴自动探测（构造一个 z 朝上的站立序列）")
    print("=" * 70)
    base = REST_JOINTS.copy()
    base = base[:, [0, 2, 1]]                 # 把 y-up 换成 z-up，模拟非标准坐标
    Jstand = np.tile(base[None], (T, 1, 1)) + rng.normal(0, 0.005, (T, 22, 3))
    ax, conf, spans = detect_up_axis(Jstand)
    print(f"  各轴平均跨度 = {[round(s,3) for s in spans]}")
    print(f"  探测到 up 轴 = {ax} (0=x,1=y,2=z)，置信度 = {conf:.2f}  → 期望 2(z)")

    print("\n" + "=" * 70)
    print("[3] Relation QA：构造右手逐渐靠近头的序列（v5：问法多样性自检）")
    print("=" * 70)
    Jrel = np.tile(REST_JOINTS[None], (T, 1, 1)).astype(float)
    # 让右手从 rest 位置线性移动到头附近
    start = REST_JOINTS[R_WRIST]; end = REST_JOINTS[HEAD] + np.array([0.05, 0, 0])
    Jrel[:, R_WRIST] = start[None] + (end - start)[None] * np.linspace(0, 1, T)[:, None]
    clip = MotionClip("SYN_demo", "SYN", "n/a.npz", fps=30.0, num_frames=T)
    seg = MotionSegment("SYN_demo_seg_0", (0, T), (0.0, T / 30.0), "raise right hand to head")
    rel_samples = gen_relation_qa(Jrel, clip, seg, "train")
    for smp in rel_samples:
        print(f"  Q: {smp.qa.question}")
        print(f"     template: {smp.qa.question_template}")
        print(f"     A: {smp.qa.answer} | evidence={[e.parts for e in smp.qa.evidence]} "
              f"| #cf={len(smp.qa.counterfactuals)} ({[c.role.value for c in smp.qa.counterfactuals]})")

    # 用许多不同 clip_id 验证问法分布大致均匀（3 选 1，不应该永远选同一种）
    print("\n  —— 问法分布抽样(200 个不同 clip_id) ——")
    from collections import Counter
    tmpl_counter = Counter()
    for k in range(200):
        c2 = MotionClip(f"SYN_demo_{k}", "SYN", "n/a.npz", fps=30.0, num_frames=T)
        s2 = gen_relation_qa(Jrel, c2, seg, "train")
        for smp in s2:
            tmpl_counter[smp.qa.question_template] += 1
    for tmpl, cnt in tmpl_counter.items():
        print(f"    {cnt:4d}x  {tmpl}")
    print(f"  → {'均匀分布在多种问法上，OK' if len(tmpl_counter) > 1 else '仍只有 1 种问法，有问题！'}")

    print("\n" + "=" * 70)
    print("[4] Motion-attribute QA：构造身体整体上移的序列")
    print("=" * 70)
    Jup = np.tile(REST_JOINTS[None], (T, 1, 1)).astype(float)
    Jup[..., 1] += np.linspace(0, 0.4, T)[:, None]    # 沿 y(=up 轴) 整体上移 0.4m
    attr_samples = gen_motion_attribute_qa(Jup, up_axis=1, clip=clip, seg=seg, split="train")
    for smp in attr_samples:
        print(f"  Q: {smp.qa.question}")
        print(f"     A: {smp.qa.answer} | {smp.qa.evidence[0].note}")

    print("\n" + "=" * 70)
    print("[5] [DEPRECATED 回归参考] 旧版 Temporal QA：两个先后片段")
    print("    （v6 起实际生成 pipeline 已改用 temporal_kinematic_qa.py，")
    print("     这里只是确认旧函数本身没被破坏，不代表当前系统行为）")
    print("=" * 70)
    clip_long = MotionClip("SYN_demo", "SYN", "n/a.npz", fps=30.0, num_frames=200)
    segA = MotionSegment("SYN_demo_seg_0",  (0, 60),   (0.0, 2.0), "raise the arm")
    segB = MotionSegment("SYN_demo_seg_90", (90, 150), (3.0, 5.0), "turn around")
    temp_samples = gen_temporal_qa(clip_long, [segB, segA], "train")  # 故意乱序传入
    for smp in temp_samples:
        print(f"  Q: {smp.qa.question}")
        print(f"     template: {smp.qa.question_template}")
        print(f"     A: {smp.qa.answer}")
        # 渲染自检：用 question_template 手动 format 一遍，应该能还原出 question
        rebuilt = smp.qa.question_template.format(
            a=smp.qa.options[0], b=smp.qa.options[1])
        assert rebuilt == smp.qa.question, "question_template 渲染不一致！"
    print("  ✓ question_template 可用于还原 question（dataloader 端重渲染的前提）")

    print("\n" + "=" * 70)
    print("[6] 全部样本过阶段0 校验")
    print("=" * 70)
    all_samples = rel_samples + attr_samples + temp_samples
    n_err = 0
    for smp in all_samples:
        issues = validate_sample(smp)
        errs = [i for i in issues if i.startswith("ERROR")]
        n_err += len(errs)
        for er in errs:
            print(f"  {smp.sample_id}: {er}")
    print(f"  共 {len(all_samples)} 条样本，ERROR 数 = {n_err}（应为 0）")

    print("\n  —— 一条样本的完整 JSON 预览 ——")
    print(sample_to_json(rel_samples[0])[:700] + "\n  ...(略)")
    print("\n自检完成。")
