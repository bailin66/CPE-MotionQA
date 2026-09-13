"""
BABEL Pose-Evidence QA  —  Phase 0 数据 Schema
================================================
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, is_dataclass
from enum import Enum
from typing import List, Optional, Tuple, Dict, Any

SCHEMA_VERSION = "0.1.0"


# ---------------------------------------------------------------------------
# 受控词表（Enum）—— 所有字段尽量用枚举，避免自由字符串导致的脏数据
# ---------------------------------------------------------------------------

class QAType(str, Enum):
    ACTION = "action"                    # 在做什么 / 是否在做某动作
    BODY_PART = "body_part"              # 哪个部位参与
    RELATION = "relation"                # 关节关系（手是否靠近头、双腿是否交替）
    TEMPORAL = "temporal"                # 先后顺序 / 阶段
    MOTION_ATTRIBUTE = "motion_attribute"  # 运动状态（上/下、顺/逆时针、快/慢）
    COUNTERFACTUAL = "counterfactual"    # 反事实表述的问题（论文核心类）


class AnswerType(str, Enum):
    YES_NO = "yes_no"
    ACTION_LABEL = "action_label"
    BODY_PART = "body_part"
    TEMPORAL_RELATION = "temporal_relation"
    DIRECTION = "direction"
    MOTION_STATE = "motion_state"
    MULTIPLE_CHOICE = "multiple_choice"
    SHORT_ANSWER = "short_answer"


class EvidenceKind(str, Enum):
    MOTION = "motion_evidence"               # 动态动作：证据来自 motion change
    CONFIGURATION = "configuration_evidence" # 静态姿势：证据来自 pose configuration


class EvidenceSource(str, Enum):
    AUTO_MAGNITUDE = "auto_magnitude"        # 运动幅度启发式 —— 只能当 baseline，不能当 GT
    AUTO_RELATION = "auto_relation"          # 距离/角度轨迹自动计算
    AUTO_CONFIG = "auto_configuration"       # 姿态构型自动计算（直立角度等）
    MAPPING_TABLE = "mapping_table"          # 领域知识校正过的映射表 —— 可作 GT
    HUMAN_VERIFIED = "human_verified"        # 人工抽检确认 —— 最可靠 GT


class RelationType(str, Enum):
    APPROACH = "approach"        # 靠近（手→头）
    RECEDE = "recede"            # 远离
    CONTACT = "contact"          # 接触（脚→地）
    ALTERNATE = "alternate"      # 交替（双腿）
    ROTATE = "rotate"            # 旋转（躯干）
    SYMMETRIC = "symmetric"      # 对称


class InterventionType(str, Enum):
    FREEZE_TO_INITIAL = "freeze_to_initial"        # MVP 首选：片段内冻结为首帧姿态
    JOINT_MASKING = "joint_masking"
    TOKEN_REPLACEMENT = "token_replacement"        # 后续方法创新阶段
    TEMPORAL_SWAPPING = "temporal_swapping"
    RELATION_BREAKING = "relation_breaking"
    NON_CAUSAL_PERTURBATION = "non_causal_perturbation"  # 扰动无关关节/尺度/速度/噪声


class ExpectedEffect(str, Enum):
    ANSWER_SHOULD_CHANGE = "answer_should_change"
    ANSWER_SHOULD_REMAIN = "answer_should_remain"


class CFRole(str, Enum):
    SENSITIVITY = "sensitivity"  # 干预的是证据 → 预期答案变化
    INVARIANCE = "invariance"    # 干预的是无关部位 → 预期答案不变


class CFValidation(str, Enum):
    ASSUMED = "assumed"                    # 仅按规则假设，未确认（默认，需后续升级）
    RECOGNIZER_CHECKED = "recognizer_checked"  # 用独立识别器确认过预期答案
    HUMAN_CHECKED = "human_checked"        # 人工确认过


class QuestionSource(str, Enum):
    TEMPLATE = "template"
    LLM_REWRITTEN = "llm_rewritten"
    HUMAN = "human"


# ---------------------------------------------------------------------------
# 身体部位词表 + SMPL 22 关节分组（只取前 22 个身体关节，正好对上）
# SMPL 关节顺序见 https://meshcapade.wiki  /  AMASS SMPL-H body joints 0..21
# ---------------------------------------------------------------------------

BODY_PART_TO_JOINTS: Dict[str, List[int]] = {
    "head":      [12, 15],              # neck, head
    "torso":     [0, 3, 6, 9],          # pelvis, spine1, spine2, spine3
    "left_arm":  [13, 16, 18, 20],      # l_collar, l_shoulder, l_elbow, l_wrist
    "right_arm": [14, 17, 19, 21],      # r_collar, r_shoulder, r_elbow, r_wrist
    "left_leg":  [1, 4, 7, 10],         # l_hip, l_knee, l_ankle, l_foot
    "right_leg": [2, 5, 8, 11],         # r_hip, r_knee, r_ankle, r_foot
}
CANONICAL_BODY_PARTS = frozenset(BODY_PART_TO_JOINTS.keys())


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Relation:
    source_part: str
    target_part: str
    relation_type: RelationType


@dataclass
class Evidence:
    """支撑答案的证据单元。"""
    kind: EvidenceKind
    parts: List[str]                       # 必须取自 CANONICAL_BODY_PARTS
    source: EvidenceSource
    frame_range: Optional[Tuple[int, int]] = None
    time_range: Optional[Tuple[float, float]] = None
    relation: Optional[Relation] = None    # relation 证据时填
    score: Optional[float] = None          # 数值强度（如运动幅度），可选
    note: Optional[str] = None


@dataclass
class Counterfactual:
    """对动作做的一次反事实干预 + 其预期结果。"""
    intervention: InterventionType
    role: CFRole
    expected_effect: ExpectedEffect
    target_parts: List[str] = field(default_factory=list)
    target_relation: Optional[Relation] = None
    target_frame_range: Optional[Tuple[int, int]] = None
    expected_answer: Optional[str] = None   # 干预后期望的答案
    validation: CFValidation = CFValidation.ASSUMED
    description: Optional[str] = None


@dataclass
class QAPair:
    qa_type: QAType
    question: str
    answer: str
    answer_type: AnswerType
    question_template: Optional[str] = None
    question_source: QuestionSource = QuestionSource.TEMPLATE
    options: Optional[List[str]] = None     # multiple_choice 时填
    evidence: List[Evidence] = field(default_factory=list)
    counterfactuals: List[Counterfactual] = field(default_factory=list)


@dataclass
class MotionClip:
    """对一段 AMASS 序列的引用（只存元信息，不存关节数组）。"""
    clip_id: str
    source_dataset: str            # e.g. "CMU"
    npz_path: str
    fps: float
    num_frames: int
    babel_sid: Optional[str] = None  # BABEL sequence id


@dataclass
class MotionSegment:
    """BABEL frame_ann 里的一个时间片段。"""
    segment_id: str
    frame_range: Tuple[int, int]
    time_range: Tuple[float, float]
    proc_label: str
    act_cat: List[str] = field(default_factory=list)


@dataclass
class QASample:
    """顶层样本：一个 clip + 涉及的片段 + 一条 QA。"""
    sample_id: str
    clip: MotionClip
    segments: List[MotionSegment]   # 一般 1 个；temporal QA 需 >=2
    qa: QAPair
    split: Optional[str] = None     # train / val / test
    schema_version: str = SCHEMA_VERSION


# ---------------------------------------------------------------------------
# 序列化 / 反序列化
# ---------------------------------------------------------------------------

def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj):
        return {k: _to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    return obj


def sample_to_json(sample: QASample, indent: int = 2) -> str:
    return json.dumps(_to_serializable(sample), ensure_ascii=False, indent=indent)


def _tuple(x) -> Optional[Tuple]:
    return tuple(x) if x is not None else None


def relation_from_dict(d: Optional[dict]) -> Optional[Relation]:
    if d is None:
        return None
    return Relation(d["source_part"], d["target_part"], RelationType(d["relation_type"]))


def evidence_from_dict(d: dict) -> Evidence:
    return Evidence(
        kind=EvidenceKind(d["kind"]),
        parts=list(d["parts"]),
        source=EvidenceSource(d["source"]),
        frame_range=_tuple(d.get("frame_range")),
        time_range=_tuple(d.get("time_range")),
        relation=relation_from_dict(d.get("relation")),
        score=d.get("score"),
        note=d.get("note"),
    )


def counterfactual_from_dict(d: dict) -> Counterfactual:
    return Counterfactual(
        intervention=InterventionType(d["intervention"]),
        role=CFRole(d["role"]),
        expected_effect=ExpectedEffect(d["expected_effect"]),
        target_parts=list(d.get("target_parts", [])),
        target_relation=relation_from_dict(d.get("target_relation")),
        target_frame_range=_tuple(d.get("target_frame_range")),
        expected_answer=d.get("expected_answer"),
        validation=CFValidation(d.get("validation", "assumed")),
        description=d.get("description"),
    )


def qapair_from_dict(d: dict) -> QAPair:
    return QAPair(
        qa_type=QAType(d["qa_type"]),
        question=d["question"],
        answer=d["answer"],
        answer_type=AnswerType(d["answer_type"]),
        question_template=d.get("question_template"),
        question_source=QuestionSource(d.get("question_source", "template")),
        options=d.get("options"),
        evidence=[evidence_from_dict(e) for e in d.get("evidence", [])],
        counterfactuals=[counterfactual_from_dict(c) for c in d.get("counterfactuals", [])],
    )


def sample_from_dict(d: dict) -> QASample:
    clip = MotionClip(**{k: d["clip"][k] for k in
                         ("clip_id", "source_dataset", "npz_path", "fps", "num_frames")
                         if k in d["clip"]},
                      babel_sid=d["clip"].get("babel_sid"))
    segments = [MotionSegment(
        segment_id=s["segment_id"],
        frame_range=_tuple(s["frame_range"]),
        time_range=_tuple(s["time_range"]),
        proc_label=s["proc_label"],
        act_cat=list(s.get("act_cat", [])),
    ) for s in d["segments"]]
    return QASample(
        sample_id=d["sample_id"],
        clip=clip,
        segments=segments,
        qa=qapair_from_dict(d["qa"]),
        split=d.get("split"),
        schema_version=d.get("schema_version", SCHEMA_VERSION),
    )


def sample_from_json(s: str) -> QASample:
    return sample_from_dict(json.loads(s))


# ---------------------------------------------------------------------------
# 校验：返回问题列表。空列表 = 通过
# ---------------------------------------------------------------------------

def validate_sample(sample: QASample) -> List[str]:
    issues: List[str] = []

    def err(msg): issues.append("ERROR: " + msg)
    def warn(msg): issues.append("WARN:  " + msg)

    # clip / segment 帧范围
    nf = sample.clip.num_frames
    for seg in sample.segments:
        s, e = seg.frame_range
        if not (0 <= s < e <= nf):
            err(f"segment {seg.segment_id} frame_range {seg.frame_range} 越界 (clip 帧数 {nf})")

    qa = sample.qa

    # temporal QA 需要 >=2 片段
    if qa.qa_type == QAType.TEMPORAL and len(sample.segments) < 2:
        err("temporal QA 至少需要 2 个 segment 才能定义先后关系")

    # multiple_choice 必须给 options 且答案在选项内
    if qa.answer_type == AnswerType.MULTIPLE_CHOICE:
        if not qa.options:
            err("multiple_choice 缺少 options")
        elif qa.answer not in qa.options:
            err(f"答案 '{qa.answer}' 不在 options 中")

    # 证据校验
    evidence_parts = set()
    for ev in qa.evidence:
        for p in ev.parts:
            evidence_parts.add(p)
            if p not in CANONICAL_BODY_PARTS:
                err(f"evidence 部位 '{p}' 不在受控词表 {sorted(CANONICAL_BODY_PARTS)}")
        if ev.source == EvidenceSource.AUTO_MAGNITUDE:
            warn(f"evidence 来源为 auto_magnitude（仅 baseline，不能当 GT）：{ev.parts}")

    # 反事实校验（核心：sensitivity/invariance 与 evidence 的一致性）
    for i, cf in enumerate(qa.counterfactuals):
        for p in cf.target_parts:
            if p not in CANONICAL_BODY_PARTS:
                err(f"反事实[{i}] target 部位 '{p}' 不在受控词表")
        tset = set(cf.target_parts)

        if cf.role == CFRole.SENSITIVITY:
            if cf.expected_effect != ExpectedEffect.ANSWER_SHOULD_CHANGE:
                err(f"反事实[{i}] role=sensitivity 但 expected_effect 不是 should_change")
            if tset and evidence_parts and not (tset & evidence_parts):
                err(f"反事实[{i}] sensitivity 干预部位 {tset} 与证据 {evidence_parts} 无交集——"
                    f"干预的不是证据，预期答案变化不成立")
            if cf.expected_answer is not None and cf.expected_answer == qa.answer:
                err(f"反事实[{i}] 预期答案变化，但 expected_answer 与原答案相同")
        elif cf.role == CFRole.INVARIANCE:
            if cf.expected_effect != ExpectedEffect.ANSWER_SHOULD_REMAIN:
                err(f"反事实[{i}] role=invariance 但 expected_effect 不是 should_remain")
            if tset and evidence_parts and (tset & evidence_parts):
                err(f"反事实[{i}] invariance 干预部位 {tset} 与证据 {evidence_parts} 有交集——"
                    f"干预到了证据，不能期望答案不变")
            if cf.expected_answer is not None and cf.expected_answer != qa.answer:
                warn(f"反事实[{i}] role=invariance 但 expected_answer 与原答案不同")

        if cf.validation == CFValidation.ASSUMED:
            warn(f"反事实[{i}] expected_answer 仅为假设(assumed)，建议后续用识别器/人工确认")

    # counterfactual 类型的 QA 建议至少带一个反事实变体
    if qa.qa_type == QAType.COUNTERFACTUAL and not qa.counterfactuals:
        warn("counterfactual 类 QA 没有挂任何 Counterfactual 变体")

    return issues


_OLD_TYPE_MAP = {
    "is_doing":   (QAType.ACTION,    AnswerType.YES_NO),
    "what_doing": (QAType.ACTION,    AnswerType.ACTION_LABEL),
    "which_part": (QAType.BODY_PART, AnswerType.BODY_PART),
}


def migrate_old_record(old: dict, clip: MotionClip, split: str = "train") -> List[QASample]:
    seg = MotionSegment(
        segment_id=f"{clip.clip_id}_seg_{old['frame_range'][0]}",
        frame_range=tuple(old["frame_range"]),
        time_range=tuple(old["time_range"]),
        proc_label=old["label"],
    )
    # 旧证据：运动幅度推得 → 标 auto_magnitude（明确它只能当 baseline）
    base_evidence = [
        Evidence(
            kind=EvidenceKind.MOTION,
            parts=list(old.get("evidence_parts", [])),
            source=EvidenceSource.AUTO_MAGNITUDE,
            frame_range=tuple(old["frame_range"]),
            time_range=tuple(old["time_range"]),
            score=max(old.get("evidence_scores", {}).values()) if old.get("evidence_scores") else None,
        )
    ]
    samples: List[QASample] = []
    for j, qap in enumerate(old.get("qa_pairs", [])):
        qa_type, ans_type = _OLD_TYPE_MAP.get(qap["type"], (QAType.ACTION, AnswerType.SHORT_ANSWER))
        cfs: List[Counterfactual] = []
        old_cf = old.get("counterfactual")
        if old_cf and qa_type != QAType.BODY_PART:
            cfs.append(Counterfactual(
                intervention=InterventionType.FREEZE_TO_INITIAL,  # 旧的零旋转 → 改为 freeze_to_initial
                role=CFRole.SENSITIVITY,
                expected_effect=ExpectedEffect.ANSWER_SHOULD_CHANGE,
                target_parts=list(old.get("evidence_parts", [])),
                target_frame_range=tuple(old["frame_range"]),
                expected_answer="No" if ans_type == AnswerType.YES_NO else None,
                validation=CFValidation.ASSUMED,
                description=old_cf.get("expected_effect"),
            ))
        samples.append(QASample(
            sample_id=f"{clip.clip_id}_{old['frame_range'][0]}_{j}",
            clip=clip,
            segments=[seg],
            qa=QAPair(
                qa_type=qa_type,
                question=qap["question"],
                answer=qap["answer"],
                answer_type=ans_type,
                question_source=QuestionSource.TEMPLATE,
                evidence=base_evidence,
                counterfactuals=cfs,
            ),
            split=split,
        ))
    return samples


# ===========================================================================
# 演示：构造 / 校验 / 序列化 / 迁移
# ===========================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Schema version:", SCHEMA_VERSION)
    print("身体部位词表:", sorted(CANONICAL_BODY_PARTS))
    print("=" * 70)

    clip = MotionClip(
        clip_id="CMU_demo_001",
        source_dataset="CMU",
        npz_path="data/amass/CMU/.../demo.npz",
        fps=120.0,
        num_frames=15024,
    )

    # ---- 示例 1：relation QA（手是否靠近头）+ 一对反事实（sensitivity + invariance）----
    seg_gesture = MotionSegment(
        segment_id="CMU_demo_001_seg_7111",
        frame_range=(7111, 7709),
        time_range=(59.26, 64.24),
        proc_label="gesture with right hand",
    )
    s1 = QASample(
        sample_id="CMU_demo_001_relation_0",
        clip=clip,
        segments=[seg_gesture],
        qa=QAPair(
            qa_type=QAType.RELATION,
            question="Is the person moving their right hand toward their head?",
            question_template="Does [right_arm] move toward [head]?",
            question_source=QuestionSource.LLM_REWRITTEN,
            answer="Yes",
            answer_type=AnswerType.YES_NO,
            evidence=[Evidence(
                kind=EvidenceKind.MOTION,
                parts=["right_arm"],
                source=EvidenceSource.MAPPING_TABLE,
                frame_range=(7111, 7709),
                time_range=(59.26, 64.24),
                relation=Relation("right_arm", "head", RelationType.APPROACH),
                score=0.0065,
            )],
            counterfactuals=[
                Counterfactual(  # sensitivity：冻结右臂 → 预期答案变 No
                    intervention=InterventionType.FREEZE_TO_INITIAL,
                    role=CFRole.SENSITIVITY,
                    expected_effect=ExpectedEffect.ANSWER_SHOULD_CHANGE,
                    target_parts=["right_arm"],
                    target_frame_range=(7111, 7709),
                    expected_answer="No",
                    validation=CFValidation.ASSUMED,
                    description="Freeze right_arm to its first-frame pose within the segment.",
                ),
                Counterfactual(  # invariance：冻结左腿(无关) → 预期答案不变
                    intervention=InterventionType.FREEZE_TO_INITIAL,
                    role=CFRole.INVARIANCE,
                    expected_effect=ExpectedEffect.ANSWER_SHOULD_REMAIN,
                    target_parts=["left_leg"],
                    target_frame_range=(7111, 7709),
                    expected_answer="Yes",
                    validation=CFValidation.ASSUMED,
                ),
            ],
        ),
        split="train",
    )

    # ---- 示例 2：temporal QA（需要 >=2 片段）----
    seg_a = MotionSegment("CMU_demo_001_seg_100", (100, 400), (0.83, 3.33), "raise the arm")
    seg_b = MotionSegment("CMU_demo_001_seg_500", (500, 800), (4.17, 6.67), "turn around")
    s2 = QASample(
        sample_id="CMU_demo_001_temporal_0",
        clip=clip,
        segments=[seg_a, seg_b],
        qa=QAPair(
            qa_type=QAType.TEMPORAL,
            question="Which action happens first, raising the arm or turning around?",
            answer="raising the arm",
            answer_type=AnswerType.TEMPORAL_RELATION,
            options=["raising the arm", "turning around"],
            evidence=[Evidence(
                kind=EvidenceKind.MOTION, parts=["right_arm"],
                source=EvidenceSource.AUTO_RELATION, frame_range=(100, 400),
            )],
        ),
        split="train",
    )
    # 注意 answer_type 这里用 TEMPORAL_RELATION，但给了 options，演示时改成 MC 更严谨：
    s2.qa.answer_type = AnswerType.MULTIPLE_CHOICE

    for tag, s in [("示例1 relation+CF", s1), ("示例2 temporal", s2)]:
        print(f"\n--- 校验 {tag} ---")
        problems = validate_sample(s)
        if not problems:
            print("  通过，无问题")
        for p in problems:
            print("  " + p)

    print("\n--- 示例1 序列化 + 反序列化往返一致性 ---")
    js = sample_to_json(s1)
    s1_back = sample_from_json(js)
    print("  round-trip 一致:", sample_to_json(s1_back) == js)
    print(js[:600] + "\n  ...(略)")

    # ---- 故意构造一个错误样本，演示校验能抓出来 ----
    print("\n--- 故意制造错误（sensitivity 干预了无关部位）---")
    bad = QASample(
        sample_id="bad", clip=clip, segments=[seg_gesture],
        qa=QAPair(
            qa_type=QAType.RELATION, question="?", answer="Yes",
            answer_type=AnswerType.YES_NO,
            evidence=[Evidence(EvidenceKind.MOTION, ["right_arm"], EvidenceSource.MAPPING_TABLE)],
            counterfactuals=[Counterfactual(
                InterventionType.FREEZE_TO_INITIAL, CFRole.SENSITIVITY,
                ExpectedEffect.ANSWER_SHOULD_CHANGE,
                target_parts=["left_leg"],  # 错：干预的不是证据
                expected_answer="No",
            )],
        ),
    )
    for p in validate_sample(bad):
        print("  " + p)

    # ---- 旧格式迁移演示 ----
    print("\n--- 旧格式迁移 ---")
    old_record = {
        "label": "gesture with right hand",
        "time_range": [59.26, 64.24],
        "frame_range": [7111, 7709],
        "evidence_parts": ["right_arm"],
        "evidence_scores": {"right_arm": 0.0065},
        "qa_pairs": [
            {"type": "is_doing", "question": "Is the person gesture with right hand?", "answer": "Yes"},
            {"type": "what_doing", "question": "What is the person doing?", "answer": "gesture with right hand"},
            {"type": "which_part", "question": "Which body parts are most relevant?", "answer": "right_arm"},
        ],
        "counterfactual": {"expected_effect": "confidence should decrease"},
    }
    migrated = migrate_old_record(old_record, clip)
    print(f"  旧记录 1 条 → 迁移出 {len(migrated)} 条 QASample")
    for m in migrated:
        probs = validate_sample(m)
        flag = "OK" if not any(p.startswith("ERROR") for p in probs) else "HAS-ERROR"
        print(f"    [{flag}] {m.sample_id}  type={m.qa.qa_type.value}  "
              f"#cf={len(m.qa.counterfactuals)}  warns={sum(p.startswith('WARN') for p in probs)}")

    print("\n完成。")
